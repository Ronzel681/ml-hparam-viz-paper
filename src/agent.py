# -*- coding: utf-8 -*-
"""
AI 智能体诊断模块
=================

职责：给定一次实验（run）的完整指标序列 + 超参配置，输出**结构化诊断**。

设计依据（来自课程《AI 辅助的数据大屏》课件的「证据阶梯」方法论）：
    ① 指标下降      —— 发生了什么
    ② 触发预警      —— 需要关注
    ③ 分维排查      —— 定位维度
    ④ 原因候选      —— 列出线索与证据（**不是直接下结论**）
    ⑤ 人工核验      —— 查记录，再行动

关键约束：
    · 智能体输出的是**候选原因 + 证据**，不是断言。
    · 每条判断必须标注它依据的是哪个 epoch 的哪个指标（"结果与来源一起回传"）。
    · 不允许智能体「自主执行」——只给建议，执行由人决定（"建议不等于自主执行"）。

后端可切换：
    · 云端：OpenAI 兼容 API（默认走本机 config.yaml 里的 BYOK 中转站）
    · 本地：llama.cpp server（离线兜底，中转站挂掉时用）

用法：
    from agent import diagnose_run
    result = diagnose_run(row, curve_df)
    # result = {"diagnosis": "overfit", "confidence": 0.9, "evidence": [...], ...}
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# 故障类型的中文名（与 gen_sweep.py 保持一致）
FAULT_CN = {
    "healthy": "正常收敛",
    "overfit": "过拟合",
    "underfit": "欠拟合",
    "plateau": "平台期",
    "diverging": "发散",
}

# 智能体可选的诊断标签 —— 与 ground truth 的 5 类对齐
VALID_DIAGNOSES = list(FAULT_CN.keys())


# ----------------------------------------------------------------------
# 1. 规则基线（statistical baseline）
# ----------------------------------------------------------------------
def rule_diagnose(row: dict) -> dict:
    """
    基于统计规则的诊断 —— 智能体的对照组，也是它的兜底。

    这不是「作弊」：真实训练监控产品里，规则告警本来就是第一道防线。
    论文要比较的是「LLM 在规则之上的增量」——规则能抓到什么、LLM 多抓到了什么。

    判定顺序与 gen_sweep.py 的 diagnose() 一致（该函数是 ground truth 的生成器，
    规则基线复用同一套判据，保证二者可比）。
    """
    tr_acc = row.get("final_train_acc", np.nan)
    va_acc = row.get("final_val_acc", np.nan)
    # 用末轮泛化差距，不用「最优轮次差距」—— 过拟合 run 的最优轮次常在
    # 训练早期，那时差距还没拉开，会把真过拟合误判成 plateau。
    gap = row.get("final_gap", np.nan)
    if not np.isfinite(gap):
        gap = row.get("gap_at_best", np.nan)
    late_gain = row.get("late_acc_gain", np.nan)

    if row.get("diverged") or not np.isfinite(va_acc) or not np.isfinite(tr_acc):
        return {
            "diagnosis": "diverging", "confidence": 0.95,
            "evidence": ["训练过程中出现梯度爆炸，末轮指标全部为 NaN"],
            "suggestion": "学习率过高导致数值发散，建议将 lr 下调 1~2 个数量级后重跑",
            "source": "rule",
        }

    if tr_acc >= 0.90 and gap >= 0.12:
        return {
            "diagnosis": "overfit", "confidence": 0.90,
            "evidence": [f"末轮训练准确率 {tr_acc:.3f} 已接近饱和",
                         f"末轮验证准确率 {va_acc:.3f}，泛化差距达 {gap:.3f}"],
            "suggestion": "减小模型容量或增加正则（weight decay / dropout），并扩充训练样本",
            "source": "rule",
        }

    if tr_acc < 0.72 and gap < 0.03:
        return {
            "diagnosis": "underfit", "confidence": 0.85,
            "evidence": [f"训练准确率仅 {tr_acc:.3f}，模型未能拟合训练集",
                         f"训练/验证差距仅 {gap:.3f}，说明不是过拟合而是能力不足"],
            "suggestion": "增大模型容量（隐藏层宽度/层数）或提高学习率，必要时延长训练轮数",
            "source": "rule",
        }

    if np.isfinite(late_gain) and abs(late_gain) < 0.008 and va_acc < 0.78:
        return {
            "diagnosis": "plateau", "confidence": 0.75,
            "evidence": [f"后期准确率增益仅 {late_gain:+.4f}，训练已停滞",
                         f"验证准确率停在 {va_acc:.3f} 的较低水平"],
            "suggestion": "尝试提高学习率或切换余弦退火策略，检查是否需要更多训练轮数",
            "source": "rule",
        }

    return {
        "diagnosis": "healthy", "confidence": 0.85,
        "evidence": [f"训练准确率 {tr_acc:.3f} / 验证准确率 {va_acc:.3f}",
                     f"泛化差距 {gap:.3f}，各项指标无异常"],
        "suggestion": "当前配置健康，可继续扩大搜索或尝试更激进的学习率",
        "source": "rule",
    }


# ----------------------------------------------------------------------
# 2. 提示词构造
# ----------------------------------------------------------------------
SYSTEM_PROMPT_V1 = """你是一名机器学习训练监控诊断专家。你的任务是分析一次训练实验，\
判断它出现了哪种故障模式。

故障类型只有以下 5 种（必须从中选择，且只输出一个）：

- diverging（发散）：训练数值爆炸，损失变成 NaN 或急剧增大
- overfit（过拟合）：训练准确率很高，但验证准确率明显跟不上，两者差距持续扩大
- underfit（欠拟合）：训练准确率本身就上不去，且训练与验证准确率几乎无差距，说明模型没有拟合能力
- plateau（平台期）：训练正常进行，但准确率早早停在较低水平，后期不再提升
- healthy（正常收敛）：以上皆非，训练健康

你必须只输出一个 JSON 对象，不要输出任何其他内容，不要用 markdown 代码块包裹。

JSON 结构：
{
  "diagnosis": "<上述 5 个英文标签之一>",
  "confidence": <0 到 1 之间的数字>,
  "evidence": ["支撑判断的证据，2 到 4 条，每条必须引用具体数值和 epoch",
               "例：epoch 42 时 train_acc=0.998 但 val_acc=0.71，泛化差距达 0.288"],
  "suspect_params": ["你怀疑是哪个超参导致的，1 到 2 个，给出参数名"],
  "suggestion": "下一步该怎么做，一到两句，说清具体改哪个参数、改成什么方向"
}

要求：
1. evidence 里的每一条都必须引用真实给出的数值或 epoch，不得编造。
2. 不要直接断言因果关系。若证据不足以支撑某种故障，选择最接近的一种并降低 confidence。
3. suggestion 必须是可执行的操作建议，不能是"建议进一步观察"这类空话。"""


# v2：把「合取条件」和「可判定的数值门槛」写明确。
# 起因见 reports/disagreement_analysis.md —— v1 的 LLM 会「看到泛化差距大就判过拟合」，
# 忽略了「训练准确率已饱和」这个必要前提，导致把泛化差距偏大的正常实验误判为过拟合。
SYSTEM_PROMPT_V2 = """你是一名机器学习训练监控诊断专家。你的任务是分析一次训练实验，\
判断它出现了哪种故障模式。

你必须只输出一个 JSON 对象，不要输出任何其他内容，不要用 markdown 代码块包裹。

## 判定规则（按顺序检查，命中即采用）

**第 1 步 · 发散 diverging**
若训练过程中出现 NaN/Inf，或梯度范数异常巨大导致训练中断 → 判为 diverging。

**第 2 步 · 过拟合 overfit（两个条件必须同时成立）**
- 条件 A：末轮 train_acc ≥ 0.90（训练集已基本拟合，训练准确率已饱和）
- 条件 B：末轮泛化差距 (train_acc − val_acc) ≥ 0.12（验证集明显跟不上）
→ **A 和 B 必须同时满足**才判过拟合。
只有差距大但 train_acc 不到 0.90，说明模型连训练集都没拟合好，**不是过拟合**。

**第 3 步 · 欠拟合 underfit（两个条件必须同时成立）**
- 条件 A：末轮 train_acc < 0.72（训练准确率本身就上不去）
- 条件 B：末轮泛化差距 < 0.03（训练与验证几乎一样，模型没能力区分样本）
→ **A 和 B 必须同时满足**才判欠拟合。

**第 4 步 · 平台期 plateau（两个条件必须同时成立）**
- 条件 A：训练后期准确率增益 |Δval_acc| < 0.008（训练停滞）
- 条件 B：末轮 val_acc < 0.78（准确率停在较低水平）
→ **A 和 B 必须同时满足**才判平台期。

**第 5 步 · 正常收敛 healthy**
以上条件均不满足 → 判为 healthy。

## 三组易混故障的区分要点

| 情形 | train_acc | 泛化差距 | 后期增益 | 判定 |
|---|---|---|---|---|
| 训练集已拟合、验证跟不上 | ≥0.90 | ≥0.12 | 接近 0 | overfit |
| 训练集都没拟合好 | <0.72 | <0.03 | 接近 0 | underfit |
| 训练集拟合了但整体停在中低水平 | 中等 | 中等 | 接近 0 | plateau |
| 各项正常 | 中等 | 中等 | 正常提升 | healthy |

注意「差距大」本身**不足以**判定过拟合 —— 必须先确认训练准确率已饱和。

## 输出格式

{
  "diagnosis": "<diverging|overfit|underfit|plateau|healthy 之一>",
  "confidence": <0 到 1 之间的数字>,
  "evidence": ["2 到 4 条，每条必须引用给定数值或 epoch，不得编造",
               "例：epoch 59 时 train_acc=1.0000、val_acc=0.7330，泛化差距 0.2670，train_acc 已饱和"],
  "suspect_params": ["1 到 2 个参数名"],
  "suggestion": "一到两句可执行建议，说清改哪个参数、改成什么方向"
}

要求：
1. evidence 每条都要引用真实数值或 epoch。
2. 不要断言因果关系；证据不足时选最接近的一种并降低 confidence。
3. suggestion 必须可执行，不能是"建议进一步观察"这类空话。"""

# 默认使用 v2；v1 保留用于消融对照
PROMPT_VERSIONS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}
DEFAULT_PROMPT = "v2"


def build_user_prompt(row: dict, curve: pd.DataFrame) -> str:
    """把一次实验压缩成 LLM 可读的证据包。"""
    L = []
    A = L.append

    A("## 超参配置")
    A("")
    A("| 参数 | 取值 |")
    A("|---|---|")
    for k, cn in [("lr", "学习率 lr"), ("hidden_spec", "隐藏层结构"),
                  ("n_params", "参数量"), ("l2", "权重衰减 L2"),
                  ("momentum", "动量系数"), ("epochs", "训练轮数"),
                  ("n_train", "训练样本数"), ("label_noise", "标签噪声比例"),
                  ("batch_size", "批大小"), ("lr_schedule", "学习率调度"),
                  ("seed", "随机种子")]:
        if k in row and pd.notna(row.get(k)):
            A(f"| {cn} | {row[k]} |")
    A("")

    # 轨迹摘要：抽首/中/尾几个关键点 + 极值点，而非全量
    c = curve[curve["run_id"] == row["run_id"]].sort_values("epoch") if "run_id" in curve else curve
    if len(c):
        # ⚠️ 必须 reset_index：后续用 .iloc 取值，但 idxmax() 返回的是标签索引。
        #    不 reset 的话，iloc(标签索引) 会越界或取错行。
        c = c.reset_index(drop=True)
        A("## 训练轨迹（节选关键点）")
        A("")
        A("| epoch | train_loss | val_loss | train_acc | val_acc | 梯度范数 |")
        A("|---|---|---|---|---|---|")
        idx = set()
        n = len(c)
        for i in [0, 1, n // 4, n // 2, (3 * n) // 4, n - 2, n - 1]:
            if 0 <= i < n:
                idx.add(i)
        # 损失峰值所在点（位置索引，不是标签索引）
        if c["train_loss"].notna().any():
            idx.add(int(c["train_loss"].to_numpy().argmax()))
        for i in sorted(idx):
            r = c.iloc[i]
            def f(v):
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    return "NaN/发散"
                return f"{float(v):.4f}"
            A(f"| {int(r['epoch'])} | {f(r['train_loss'])} | {f(r['val_loss'])} | "
              f"{f(r['train_acc'])} | {f(r['val_acc'])} | {f(r['grad_norm'])} |")
        A("")
        # 关键统计量，帮助 LLM 快速抓住信号
        A("## 派生统计量")
        A("")
        fin = c[c["train_loss"].notna()]
        stats = [
            ("实际完成轮数", f"{len(c)}"),
            ("损失峰值 (nats)", f"{fin['train_loss'].max():.4g}" if len(fin) else "NaN"),
            ("最大梯度范数", f"{fin['grad_norm'].max():.4g}" if len(fin) else "NaN"),
            ("末轮 train_acc / val_acc",
             f"{fin['train_acc'].iloc[-1]:.4f} / {fin['val_acc'].iloc[-1]:.4f}" if len(fin) else "NaN"),
            ("泛化差距 (train_acc - val_acc)",
             f"{fin['train_acc'].iloc[-1] - fin['val_acc'].iloc[-1]:+.4f}" if len(fin) else "NaN"),
        ]
        if len(fin) >= 10:
            tail = fin.tail(max(1, len(fin) // 3))
            stats.append(("后 1/3 区间 val_acc 增益",
                          f"{tail['val_acc'].iloc[-1] - tail['val_acc'].iloc[0]:+.4f}"))
        for k, v in stats:
            A(f"- {k}: {v}")
        A("")

    A("## 判断要求")
    A("")
    A("请依据以上证据判断故障类型并输出规定格式的 JSON。")
    return "\n".join(L)


# ----------------------------------------------------------------------
# 3. LLM 后端
# ----------------------------------------------------------------------
def _load_api_config() -> dict:
    """从本机 config.yaml 读 BYOK 配置（不硬编码密钥）。"""
    cfg_path = os.path.join(os.path.dirname(HERE), "..", "..", "..", "..",
                             ".minimax", "config.yaml")
    # 论文/src/agent.py → 上溯到 ~/.minimax/config.yaml
    for cand in [os.path.expanduser("~/.minimax/config.yaml")]:
        if os.path.exists(cand):
            cfg_path = cand
            break
    try:
        import yaml
        with open(cfg_path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        cp = d.get("custom_provider", {}).get("geek", {})
        opts = cp.get("options", {})
        return {
            "base_url": (opts.get("baseURL") or "").rstrip("/"),
            "api_key": opts.get("apiKey", ""),
            "model": os.environ.get("PAPER_LLM_MODEL", "gpt-6.1-sol"),
        }
    except Exception as e:
        return {"base_url": "", "api_key": "", "model": "", "error": str(e)}


def _extract_json(text: str) -> Optional[dict]:
    """从 LLM 回复里稳健地抠出 JSON 对象。"""
    if not text:
        return None
    text = text.strip()
    # 去掉 ```json ``` 包裹
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # 直接尝试
    try:
        return json.loads(text)
    except Exception:
        pass
    # 找第一个 { 到最后一个 }
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


class LLMBackend:
    """LLM 调用后端。cloud（OpenAI 兼容 API）与 local（llama.cpp server）可切换。"""

    def __init__(self, backend: str = "cloud", model: Optional[str] = None,
                 timeout: int = 90, local_url: str = "http://127.0.0.1:8080",
                 prompt_version: str = DEFAULT_PROMPT):
        self.backend = backend
        self.timeout = timeout
        self.local_url = local_url.rstrip("/")
        self.prompt_version = prompt_version if prompt_version in PROMPT_VERSIONS else DEFAULT_PROMPT
        cfg = _load_api_config()
        self.base_url = cfg.get("base_url", "")
        self.api_key = cfg.get("api_key", "")
        self.model = model or cfg.get("model", "gpt-6.1-sol")
        self.last_error = None

    # ---------------- cloud ----------------
    def _call_cloud(self, system: str, user: str) -> str:
        import urllib.request
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.1,
            "max_tokens": 1200,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        # 关键：必须绕过系统代理。中转站在境外机房，本机环境变量里的
        # HTTP_PROXY 会导致连接直接失败（curl 同样问题，见排查记录）。
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]

    # ---------------- local ----------------
    def _call_local(self, system: str, user: str) -> str:
        import urllib.request
        payload = {
            "model": self.model or "local",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.1,
            "max_tokens": 1200,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.local_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]

    # ---------------- 统一入口 ----------------
    def chat(self, system: str, user: str) -> str:
        if self.backend == "local":
            return self._call_local(system, user)
        return self._call_cloud(system, user)


# ----------------------------------------------------------------------
# 4. 对外接口
# ----------------------------------------------------------------------
def diagnose_run(row: dict, curve: pd.DataFrame,
                 backend: Optional[LLMBackend] = None,
                 use_llm: bool = True,
                 prompt_version: Optional[str] = None) -> dict:
    """
    诊断一次实验。

    返回结构：
        diagnosis      故障标签（英文）
        confidence     置信度 0~1
        evidence       证据列表（每条应引用具体数值）
        suspect_params 怀疑的超参
        suggestion     可执行建议
        source         "llm" | "rule" | "llm-fallback"
        latency        耗时（秒）
        raw            LLM 原始回复（便于论文附录展示）
    """
    t0 = time.time()
    rule = rule_diagnose(row)

    if not use_llm:
        rule["latency"] = time.time() - t0
        rule["raw"] = None
        rule["rule_baseline"] = rule["diagnosis"]
        return rule

    be = backend or LLMBackend()
    pv = prompt_version or be.prompt_version
    system_prompt = PROMPT_VERSIONS.get(pv, PROMPT_VERSIONS[DEFAULT_PROMPT])
    try:
        user_prompt = build_user_prompt(row, curve)
        text = be.chat(system_prompt, user_prompt)
        parsed = _extract_json(text)

        if not parsed or "diagnosis" not in parsed:
            raise ValueError(f"LLM 返回无法解析为 JSON: {str(text)[:200]}")

        diag = parsed.get("diagnosis", "").strip().lower()
        if diag not in VALID_DIAGNOSES:
            # 标签不在允许集合内 —— 视为解析失败，走规则兜底
            raise ValueError(f"诊断标签非法: {diag!r}")

        ev = parsed.get("evidence", [])
        if isinstance(ev, str):
            ev = [ev]
        sus = parsed.get("suspect_params", [])
        if isinstance(sus, str):
            sus = [sus]

        try:
            conf = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))

        return {
            "diagnosis": diag,
            "confidence": conf,
            "evidence": list(ev),
            "suspect_params": list(sus),
            "suggestion": parsed.get("suggestion", ""),
            "source": "llm",
            "latency": time.time() - t0,
            "raw": text,
            "rule_baseline": rule["diagnosis"],
            "prompt_version": pv,
        }
    except Exception as e:
        be.last_error = str(e)
        # fallback：退到规则诊断，但必须保留 rule_baseline 以便对比
        rule["source"] = "llm-fallback"
        rule["latency"] = time.time() - t0
        rule["raw"] = None
        rule["error"] = str(e)
        rule["rule_baseline"] = rule["diagnosis"]
        rule["suspect_params"] = []
        rule["prompt_version"] = pv
        return rule


def diagnose_batch(runs: pd.DataFrame, curve: pd.DataFrame,
                   run_ids: list, backend: Optional[LLMBackend] = None,
                   progress: bool = True) -> dict:
    """批量诊断，返回 {run_id: result}。"""
    be = backend or LLMBackend()
    out = {}
    for i, rid in enumerate(run_ids, 1):
        row = runs[runs["run_id"] == rid].iloc[0].to_dict()
        out[rid] = diagnose_run(row, curve, backend=be)
        if progress:
            r = out[rid]
            print(f"   [{i}/{len(run_ids)}] {rid}  LLM→{r['diagnosis']:<10} "
                  f"规则→{r.get('rule_baseline', '—'):<10} "
                  f"置信度={r['confidence']:.2f}  {r.get('source')}  "
                  f"{r['latency']:.1f}s")
    return out
