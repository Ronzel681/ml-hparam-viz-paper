# -*- coding: utf-8 -*-
"""
系统端到端自检
==============

不靠「页面能打开」判断系统可用 —— 那样只能证明 Flask 在监听。
本脚本用**真实的 Dash 回调协议**发请求，验证每个回调真的能跑通并返回正确数据。

被检对象：
    ① 平行坐标图回调       —— 选中 run 后图要更新，且 customdata 带 run_id
    ② 详情回调             —— 指标卡 / 曲线图 / 逐 epoch 表都要有内容
    ③ 智能体诊断回调       —— 真实调用 LLM，校验返回结构与标签合法性
    ④ 评估面板回调         —— 诊断记录要能汇总成对照表

用法：
    python test_app.py            # 需要 app.py 已在 8050 端口运行
    python test_app.py --start    # 自动拉起服务再测（测完关掉）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/opt/anaconda3/envs/mapper-py312/bin/python"
BASE = "http://127.0.0.1:8050"

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = ""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'✓' if ok else '✗'} {name}" + (f"  —— {detail}" if detail else ""))


def callback_key(app, contains: str) -> str:
    """
    从应用真实注册的回调里按特征串取 output key。

    不手写 output 字符串 —— Dash 的键格式（`..id.prop..` vs `id.prop`）极易写错，
    手写会得到 "Callback function not found" 这种与代码无关的误导性报错。
    """
    hits = [k for k in app.callback_map.keys() if contains in k]
    if len(hits) != 1:
        raise RuntimeError(f"回调键匹配不唯一: {contains} -> {hits}")
    return hits[0]


def load_app():
    """导入 app 模块并建应用实例（只为取 callback_map）。"""
    import app as appmod
    return appmod.create_app()


def post(path: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    # 绕过系统代理（本机环境有 HTTP_PROXY，直连 localhost 也要明确关闭）
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str, timeout: int = 30) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{BASE}{path}", timeout=timeout) as r:
        return r.read().decode("utf-8")


def wait_ready(timeout: int = 60) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            get("/", timeout=5)
            return True
        except Exception:
            time.sleep(1)
    return False


# ----------------------------------------------------------------------
def test_index():
    print("\n[1] 页面可达")
    html = get("/")
    check("首页返回 HTML", "<html" in html.lower() or "<!doctype" in html.lower())
    check("页面包含应用标题", "超参数可视化" in html)


def test_parallel_callback(app):
    print("\n[2] 平行坐标图回调")
    key = callback_key(app, "parallel-fig.figure")
    payload = {
        "output": key,
        # ⚠️ 单输出回调的 outputs 必须是 dict，不能是 list。
        #    用 list 会被 Dash 判成 "wildcard multi-output" 并抛 500。
        "outputs": {"id": "parallel-fig", "property": "figure"},
        "inputs": [{"id": "selected-run", "property": "data", "value": None}],
        "changedPropIds": ["selected-run.data"],
    }
    r = post("/_dash-update-component", payload)
    resp = r["response"]
    # 单输出回调：response 直接就是返回值本身
    fig = resp["parallel-fig"]["figure"] if (
        isinstance(resp, dict) and "parallel-fig" in resp) else resp
    check("返回 figure 对象", isinstance(fig, dict) and "data" in fig)
    check("图中有数据轨迹", len(fig.get("data", [])) > 0,
          f"{len(fig.get('data', []))} 条 trace")
    # 冗余编码：每条 trace 应带 marker.symbol
    syms = {t.get("marker", {}).get("symbol") for t in fig.get("data", []) if t.get("marker")}
    check("轨迹带形状标记（冗余编码）", len(syms) > 1, f"符号集合={sorted(x for x in syms if x)}")
    # customdata 必须带 run_id，供点击回传
    has_cd = any(t.get("customdata") for t in fig.get("data", []))
    check("轨迹带 customdata（供点击选中）", has_cd)


def test_detail_callback(app):
    print("\n[3] 实验详情回调")
    key = callback_key(app, "run-summary.children")
    payload = {
        "output": key,
        "outputs": [
            {"id": "selected-run", "property": "data"},
            {"id": "run-summary", "property": "children"},
            {"id": "curve-fig", "property": "figure"},
            {"id": "curve-table", "property": "data"},
            {"id": "btn-diagnose", "property": "disabled"},
        ],
        "inputs": [
            {"id": "parallel-fig", "property": "clickData", "value": None},
            {"id": "filter-fault", "property": "value", "value": []},
            {"id": "filter-diverged", "property": "value", "value": []},
        ],
        "state": [{"id": "selected-run", "property": "data", "value": None}],
        "changedPropIds": ["filter-fault.value"],
    }
    r = post("/_dash-update-component", payload)
    resp = r["response"]
    rid = resp["selected-run"]["data"]
    check("自动选中一个实验", bool(rid), f"run_id={rid}")
    check("指标卡有内容", len(json.dumps(resp["run-summary"], ensure_ascii=False)) > 100)
    check("曲线图有轨迹", len(resp["curve-fig"]["figure"].get("data", [])) > 0)
    tdata = resp["curve-table"]["data"]
    check("逐 epoch 表有行", len(tdata) > 0, f"{len(tdata)} 行")
    check("诊断按钮已启用", resp["btn-diagnose"]["disabled"] is False)
    return rid


def test_diagnose_callback(app, rid: str):
    print(f"\n[4] 智能体诊断回调（run={rid}）")
    key = callback_key(app, "diag-panel.children")
    payload = {
        "output": key,
        "outputs": [
            {"id": "diag-panel", "property": "children"},
            {"id": "diag-status", "property": "children"},
            {"id": "diag-store", "property": "data"},
        ],
        "inputs": [{"id": "btn-diagnose", "property": "n_clicks", "value": 1}],
        "state": [
            {"id": "selected-run", "property": "data", "value": rid},
            {"id": "diag-store", "property": "data", "value": {}},
        ],
        "changedPropIds": ["btn-diagnose.n_clicks"],
    }
    t0 = time.time()
    r = post("/_dash-update-component", payload, timeout=180)
    dt = time.time() - t0
    resp = r["response"]
    panel = json.dumps(resp["diag-panel"], ensure_ascii=False)
    check("诊断面板返回内容", len(panel) > 50)
    check("包含置信度字段", "置信度" in panel)
    check("包含证据条目", "证据" in panel)
    store = resp["diag-store"]["data"]
    check("诊断结果入 store", bool(store) and rid in store)
    if store and rid in store:
        d = store[rid]
        check("诊断标签合法", d.get("diagnosis") in
              ["healthy", "overfit", "underfit", "plateau", "diverging"],
              f"diagnosis={d.get('diagnosis')}")
        check("证据非空", len(d.get("evidence", [])) > 0,
              f"{len(d.get('evidence', []))} 条")
        check("置信度在 [0,1]", 0 <= float(d.get("confidence", -1)) <= 1)
        check("有可执行建议", bool(d.get("suggestion")))
    print(f"      实际耗时 {dt:.1f}s")


def test_eval_callback(app, rid: str):
    print("\n[5] 评估面板回调")
    key = callback_key(app, "eval-panel.children")
    payload = {
        "output": key,
        # 单输出：outputs 用 dict
        "outputs": {"id": "eval-panel", "property": "children"},
        "inputs": [{"id": "diag-store", "property": "data",
                    "value": {rid: {"diagnosis": "overfit", "confidence": 0.9,
                                    "rule_baseline": "overfit", "evidence": ["x"],
                                    "suggestion": "y", "source": "llm", "latency": 1.0}}}],
        "changedPropIds": ["diag-store.data"],
    }
    r = post("/_dash-update-component", payload)
    resp = r["response"]
    # 单输出回调：response 直接是返回值，不包 {"id": {...}}
    panel_obj = resp["eval-panel"]["children"] if (
        isinstance(resp, dict) and "eval-panel" in resp) else resp
    panel = json.dumps(panel_obj, ensure_ascii=False)
    check("评估面板返回内容", len(panel) > 50)
    check("包含对照表头", "参考标签" in panel and "智能体判断" in panel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", action="store_true", help="自动拉起服务")
    args = ap.parse_args()

    proc = None
    app = None
    if args.start:
        print("拉起服务 ...")
        proc = subprocess.Popen([PY, os.path.join(HERE, "app.py"), "--port", "8050"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                cwd=HERE)
    try:
        if not wait_ready():
            print("服务未就绪")
            return 1
        app = load_app()
        test_index()
        test_parallel_callback(app)
        rid = test_detail_callback(app)
        test_diagnose_callback(app, rid)
        test_eval_callback(app, rid)
        print(f"\n{'='*56}")
        print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
        if FAIL:
            print("失败项：" + "、".join(FAIL))
        return 0 if not FAIL else 1
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
