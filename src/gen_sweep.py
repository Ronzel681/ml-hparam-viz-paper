# -*- coding: utf-8 -*-
"""
超参 Sweep 生成器 —— 论文的数据底座
=====================================

产出两个文件（均在 ../data/ 下）：
    runs.csv     每个 run 一行：超参 + 最终指标 + ground truth 故障标签
    curves.csv   每个 run 每个 epoch 一行：loss / acc / grad_norm / param_norm 轨迹

设计要点
--------
1. **故障模式是故意注入的，每条记录都有 ground truth 标签**。
   这让第 5 章可以拿「已知故障」评测智能体诊断准确率，而不是自说自话。

2. 四类受控故障（对应训练监控的真实痛点）：
       diverging   学习率过大 → 损失发散
       overfit     模型容量过大 + 训练集小 + 正则缺失 → 训练/验证差距持续扩大
       underfit    模型容量过小 → 训练与验证准确率双低
       plateau     学习率过小 + 早停 → 早早收敛到平台期

3. 数据来自 make_dataset() 固定种子合成，**每条记录带完整超参与种子，
   可逐位复现**。manifest.json 记录数据集合成参数与代码 sha256。

用法：
    python gen_sweep.py                # 默认 48 组
    python gen_sweep.py --n-runs 64    # 加大规模
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import asdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlp import make_dataset, train_one, records_to_dicts  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# 数据集合成参数（写进 manifest，保证可复现）
DATASET = dict(
    n_samples=4000, n_features=20, n_informative=12,
    n_classes=3, class_sep=0.8, flip_y=0.02, noise_features=0.15, seed=0,
)


# ----------------------------------------------------------------------
# Sweep 配置空间
# ----------------------------------------------------------------------
def build_sweep_configs(n_runs: int, rng: np.random.Generator,
                        reps_per_anchor: int = 3) -> list:
    """
    构造 n_runs 组配置。

    锚点组每类故障跑 reps_per_anchor 个不同随机种子 —— 单个样本无法支撑
    统计判定，报「准确率」需要重复。随机种子不同会改变初始化与批次顺序，
    同一超参在不同种子下的表现差异正是「随机性」这一维度的体现。

    前面的锚点负责保证四类故障和 healthy 都有**确定存在的样本**；
    其余为随机采样，覆盖超参空间。
    """
    configs = []

    # ---- 锚点：每类故障各至少一组，且参数差异极端、诊断结论明确 ----
    anchors = [
        # mode,        hidden,  lr,    l2,      mom,  epochs, n_train, label_noise, note
        ("healthy",    [64],   0.05, 1e-4,   0.9,  40,     3000,    0.00, "基准配置：应正常收敛"),
        ("diverging",  [64],   3.00, 0.0,    0.9,  40,     3000,    0.00, "学习率过大，预期发散"),
        ("overfit",    [256],  0.05, 0.0,    0.9,  60,     300,     0.00, "大模型+小数据+无正则，预期过拟合"),
        ("underfit",   [2],    0.01, 0.0,    0.9,  40,     3000,    0.00, "隐藏层极窄+学习率偏小，预期欠拟合"),
        ("plateau",    [64],   0.0008, 0.0,  0.9,  40,     3000,    0.00, "学习率过小，预期平台期"),
    ]
    for mode, hidden, lr, l2, mom, epochs, n_train, lnoise, note in anchors:
        for rep in range(reps_per_anchor):
            configs.append(dict(
                fault_mode=None, intended_mode=mode, hidden=hidden, lr=lr, l2=l2,
                momentum=mom, epochs=epochs, n_train=n_train, label_noise=lnoise,
                lr_schedule="constant", batch_size=64,
                seed=int(rng.integers(0, 10_000)),
                note=note, is_anchor=True, anchor_rep=rep))

    # ---- 随机采样：覆盖空间 ----
    # 注意：随机采样也可能撞上极端超参（如 lr>1），那些 run 实际会发散。
    # 所以 fault_mode 不在这里写死，而是**跑完后由 diagnose() 从实际指标判定**，
    # 保证 ground truth 反映真实发生的事，而不是「我打算让它变成什么」。
    hidden_choices = [[4], [8], [16], [32], [64], [128], [256],
                      [32, 32], [64, 32], [128, 64], [256, 128]]
    while len(configs) < n_runs:
        hidden = hidden_choices[int(rng.integers(0, len(hidden_choices)))]
        n_layers = len(hidden)
        # 随机采样 lr（对数均匀）。
        # 上界取 10^0.5≈3.2：更大的 lr 在本任务上必然发散，会让 sweep 里
        # 塞满「随机发散」的 run，反而稀释了可分析的样本多样性。
        # 发散样本由锚点组 run-002 专门提供。
        lr = float(10 ** rng.uniform(-3.7, 0.5))
        l2 = float(10 ** rng.uniform(-6, -1)) if rng.random() < 0.5 else 0.0
        momentum = float(rng.choice([0.0, 0.5, 0.9, 0.95]))
        epochs = int(rng.choice([20, 30, 40, 60, 80]))
        n_train = int(rng.choice([150, 300, 600, 1200, 3000]))
        label_noise = float(rng.choice([0.0, 0.0, 0.05, 0.10, 0.20]))
        lr_schedule = str(rng.choice(["constant", "cosine"]))
        configs.append(dict(
            fault_mode=None, intended_mode=None, hidden=hidden, lr=lr, l2=l2, momentum=momentum,
            epochs=epochs, n_train=n_train, label_noise=label_noise,
            lr_schedule=lr_schedule, batch_size=int(rng.choice([32, 64, 128])),
            seed=int(rng.integers(0, 10_000)), note="随机采样", is_anchor=False,
            anchor_rep=-1))

    return configs[:n_runs]


# ----------------------------------------------------------------------
# Ground truth 判定：只依据实际观测到的指标，不依据配置意图
# ----------------------------------------------------------------------
def diagnose(row: dict) -> str:
    """
    根据 run 的实际训练结果判定故障类型。

    判定顺序有讲究——**先判发散**，因为发散时其他指标全是 NaN/垃圾值，
    判据必须短路，否则会被后面的规则误分类。

    各判据对应训练监控里**最本质的可观测信号**，而不是配置意图：
        diverging  训练过程数值爆炸，指标全部失效
        overfit    训练准确率接近饱和，与验证准确率在**末轮**出现稳定差距
        underfit   末轮训练准确率本身就低，且训练/验证无差距 → 模型没能力区分样本
        plateau    正常收敛但准确率停在较低水平，后期不再提升
        healthy    以上皆非

    阈值来源：由实测分布统计后回填，非拍脑袋。
    """
    # ① 发散：训练过程中出现过梯度爆炸或非有限 loss
    if row["diverged"]:
        return "diverging"

    tr_acc = row["final_train_acc"]
    va_acc = row["final_val_acc"]
    # 用末轮差距，不用「最优轮次差距」—— 过拟合 run 的最优轮次常在训练早期，
    # 那时泛化差距还没拉开，用 gap_at_best 会把真过拟合误判成 plateau。
    # 实测 run-008 末轮 train_acc=1.000 / val_acc=0.678（差距 0.322），
    # 但 gap_at_best 只有 0.062，被误判成 plateau —— LLM 反而判对了。
    gap = row.get("final_gap", np.nan)
    if not np.isfinite(gap):
        gap = row.get("gap_at_best", np.nan)
    late_gain = row.get("late_acc_gain", np.nan)

    if not np.isfinite(va_acc) or not np.isfinite(tr_acc):
        return "diverging"

    # ② 过拟合 —— 必须排在平台期之前。
    #    实测中过拟合的 run 后期 val_acc 同样不再提升，单看 late_gain
    #    会把它误判成 plateau。末轮泛化差距才是决定性信号。
    if tr_acc >= 0.90 and gap >= 0.12:
        return "overfit"

    # ③ 欠拟合 —— 训练准确率上不去，且训练/验证几乎无差距。
    #    「gap 小」是关键：gap 大说明模型在拟合，gap 小才说明拟合不动。
    if tr_acc < 0.72 and gap < 0.03:
        return "underfit"

    # ④ 平台期 —— 正常收敛，但准确率停在较低水平且后期不再提升
    if np.isfinite(late_gain) and abs(late_gain) < 0.008 and va_acc < 0.78:
        return "plateau"

    return "healthy"


# ----------------------------------------------------------------------
# 运行一个配置
# ----------------------------------------------------------------------
def run_config(cfg: dict, Xtr, ytr, Xva, yva) -> tuple:
    """跑一个配置，返回 (run_summary_dict, curves_records)。"""
    n_train = min(cfg["n_train"], len(Xtr))
    # 按类别分层抽样，保证子集仍覆盖全部类别
    rng_sub = np.random.default_rng(cfg["seed"])
    idx = []
    for cls in np.unique(ytr):
        cls_idx = np.where(ytr == cls)[0]
        k = max(1, int(round(n_train * len(cls_idx) / len(ytr))))
        idx.extend(rng_sub.choice(cls_idx, size=min(k, len(cls_idx)), replace=False))
    idx = np.array(sorted(idx))
    Xs, ys = Xtr[idx], ytr[idx]

    # 标签噪声：随机翻转 label_noise 比例的标签
    yn = ys.copy()
    if cfg["label_noise"] > 0:
        flip_mask = rng_sub.random(len(ys)) < cfg["label_noise"]
        yn[flip_mask] = rng_sub.integers(0, 3, size=int(flip_mask.sum()))

    t0 = time.time()
    records = train_one(
        Xs, yn, Xva, yva,
        hidden=cfg["hidden"], lr=cfg["lr"], momentum=cfg["momentum"],
        l2=cfg["l2"], seed=cfg["seed"], epochs=cfg["epochs"],
        batch_size=cfg["batch_size"], lr_schedule=cfg["lr_schedule"])
    wall = time.time() - t0

    curves = records_to_dicts(records)
    valid = [r for r in curves if np.isfinite(r["train_loss"])]
    # 真正的发散标志：训练循环因梯度爆炸提前退出（curves 里带 NaN 尾记录）
    diverged = any(not np.isfinite(r["train_loss"]) for r in curves)

    # ---- 汇总指标 ----
    if not valid:
        summary = dict(
            final_train_loss=np.nan, final_val_loss=np.nan,
            final_train_acc=np.nan, final_val_acc=np.nan,
            best_val_loss=np.nan, best_val_acc=np.nan,
            best_epoch=-1, gap_at_best=np.nan, final_gap=np.nan,
            max_grad_norm=np.nan, final_grad_norm=np.nan,
            final_param_norm=np.nan, diverged=True, plateau=False,
            epochs_completed=len(curves), wall_time_sec=wall,
            loss_growth_last5=np.nan, acc_gain_last5=np.nan,
            late_acc_gain=np.nan, diverge_epoch=(
                next((r["epoch"] for r in curves if not np.isfinite(r["train_loss"])), -1)))
    else:
        last = valid[-1]
        best = min(valid, key=lambda r: r["val_loss"])
        tail = valid[-5:]
        loss_growth = (tail[-1]["train_loss"] - tail[0]["train_loss"]) if len(tail) >= 5 else np.nan
        acc_gain = (tail[-1]["val_acc"] - tail[0]["val_acc"]) if len(tail) >= 5 else np.nan
        # 平台期判据：后 1/3 训练区间里 val_acc 提升极小
        third = max(1, len(valid) // 3)
        late = valid[-third:]
        late_gain = late[-1]["val_acc"] - late[0]["val_acc"] if len(late) >= 2 else np.nan
        summary = dict(
            final_train_loss=last["train_loss"], final_val_loss=last["val_loss"],
            final_train_acc=last["train_acc"], final_val_acc=last["val_acc"],
            # final_gap：末轮的泛化差距。过拟合的决定性信号。
            # ⚠️ 不能用 gap_at_best（最优轮次的差距）—— 过拟合 run 的最优轮次
            #    常在训练早期，那时泛化差距还没拉开，会把真过拟合误判成 plateau。
            #    实测 run-008 末轮 train_acc=1.000/val_acc=0.678（差距 0.322），
            #    但 gap_at_best 只有 0.062，被误判成 plateau。
            final_gap=last["train_acc"] - last["val_acc"],
            best_val_loss=best["val_loss"], best_val_acc=best["val_acc"],
            best_epoch=best["epoch"], gap_at_best=best["train_acc"] - best["val_acc"],
            max_grad_norm=max(r["grad_norm"] for r in valid),
            final_grad_norm=last["grad_norm"], final_param_norm=last["param_norm"],
            diverged=diverged, plateau=bool(np.isfinite(late_gain) and late_gain < 0.005),
            epochs_completed=len(curves), wall_time_sec=wall,
            loss_growth_last5=loss_growth, acc_gain_last5=acc_gain,
            late_acc_gain=late_gain, diverge_epoch=-1)

    row = dict(cfg)
    row["hidden_layers"] = len(cfg["hidden"])
    row["hidden_width"] = cfg["hidden"][0]
    row["hidden_spec"] = "-".join(str(h) for h in cfg["hidden"])
    dims = [DATASET["n_features"]] + list(cfg["hidden"]) + [DATASET["n_classes"]]
    row["n_params"] = int(sum(dims[i] * dims[i + 1] + dims[i + 1]
                              for i in range(len(dims) - 1)))
    # 损失峰值：区分「彻底发散」与「早期震荡后自愈」两类不同问题
    finite_losses = [r["train_loss"] for r in curves if np.isfinite(r["train_loss"])]
    row["loss_peak"] = max(finite_losses) if finite_losses else np.nan
    row["partially_diverged"] = bool(np.isfinite(row["loss_peak"]) and row["loss_peak"] > 100)
    row.update(summary)
    # ground truth 由实际指标判定，而非配置意图
    row["fault_mode"] = diagnose(row)
    return row, curves


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("① 合成数据集 ...")
    Xtr, ytr, Xva, yva = make_dataset(**DATASET)
    print(f"   train={Xtr.shape}  val={Xva.shape}  classes={len(np.unique(ytr))}")

    print("② 构造 sweep 配置 ...")
    configs = build_sweep_configs(args.n_runs, rng)
    print(f"   {len(configs)} 组（其中锚点 {sum(c['is_anchor'] for c in configs)} 组）")

    print("③ 逐组训练 ...")
    runs, all_curves = [], []
    t0 = time.time()
    for i, cfg in enumerate(configs, 1):
        row, curves = run_config(cfg, Xtr, ytr, Xva, yva)
        rid = f"run-{i:03d}"
        row["run_id"] = rid
        for c in curves:
            c["run_id"] = rid
            c["fault_mode"] = row["fault_mode"]
        runs.append(row)
        all_curves.extend(curves)
        tag = "发散" if row["diverged"] else f"val_acc={row['final_val_acc']:.3f}"
        print(f"   [{i:2d}/{len(configs)}] {rid} {row['fault_mode']:<11} {tag}")

    runs_df = pd.DataFrame(runs)
    curves_df = pd.DataFrame(all_curves)

    runs_path = os.path.join(DATA, "runs.csv")
    curves_path = os.path.join(DATA, "curves.csv")
    runs_df.to_csv(runs_path, index=False)
    curves_df.to_csv(curves_path, index=False)

    # ---- manifest：可复现性凭证 ----
    src_path = os.path.join(HERE, "gen_sweep.py")
    mlp_path = os.path.join(HERE, "mlp.py")
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_runs": len(runs_df),
        "n_curve_rows": len(curves_df),
        "sweep_seed": args.seed,
        "dataset_params": DATASET,
        "dataset_note": "本机自产合成数据，非任何公开数据集子集，非真实业务数据",
        "code_sha256": {
            "gen_sweep.py": hashlib.sha256(open(src_path, "rb").read()).hexdigest(),
            "mlp.py": hashlib.sha256(open(mlp_path, "rb").read()).hexdigest(),
        },
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "files": {
            "runs.csv": {"sha256": hashlib.sha256(open(runs_path, "rb").read()).hexdigest(),
                         "rows": len(runs_df)},
            "curves.csv": {"sha256": hashlib.sha256(open(curves_path, "rb").read()).hexdigest(),
                           "rows": len(curves_df)},
        },
    }
    with open(os.path.join(DATA, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # ---- 分布报告 ----
    print(f"\n④ 完成，用时 {time.time() - t0:.1f}s")
    print(f"   runs.csv    {runs_df.shape}")
    print(f"   curves.csv  {curves_df.shape}")
    print("\n--- ground truth 故障分布（由实际指标判定）---")
    print(runs_df["fault_mode"].value_counts().to_string())
    print("\n--- 各故障组的关键指标均值 ---")
    agg = runs_df.groupby("fault_mode").agg(
        n=("run_id", "count"),
        val_acc=("final_val_acc", "mean"),
        train_acc=("final_train_acc", "mean"),
        gap=("gap_at_best", "mean"),
        max_grad=("max_grad_norm", "mean"),
        late_gain=("late_acc_gain", "mean"),
    ).round(3)
    print(agg.to_string())

    # 锚点组「注入意图 vs 实测判定」的一致性 —— 这是数据可信度的自证
    anc = runs_df[runs_df["is_anchor"]]
    if len(anc):
        agree = (anc["intended_mode"] == anc["fault_mode"]).mean()
        print(f"\n--- 锚点组：注入意图 vs 实测判定 一致率 {agree:.0%} "
              f"({int(agree * len(anc))}/{len(anc)}) ---")
        cross = pd.crosstab(anc["intended_mode"], anc["fault_mode"])
        print(cross.to_string())

    print("\n--- 数据指纹 ---")
    for name, meta in manifest["files"].items():
        print(f"   {name}  sha256={meta['sha256'][:32]}…  rows={meta['rows']}")


if __name__ == "__main__":
    main()
