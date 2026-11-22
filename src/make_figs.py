# -*- coding: utf-8 -*-
"""
可视化脚本（第 4 章素材）
======================

产出（均在 ../out/）：
    fig1_parallel_coordinates.png   超参 → 指标的平行坐标图
    fig2_loss_curves.png            多 run 收敛轨迹叠加
    fig3_corr_heatmap.png           超参-指标相关性热图（发散色阶，0 为中性中心）

课程验收标准（每张图逐条自检，写在验收报告里）：
    1. 数据不变     —— 所有图只读 runs.csv / curves.csv，不改任何数值
    2. 单位正确     —— 每个坐标轴都标注单位与量纲
    3. 0 中心       —— 发散色阶用 TwoSlopeNorm(vcenter=0)，实测极值定范围
    4. 图例完整     —— 全部故障类别都在图例里，不做 handles[:n] 硬截
    5. 冗余编码     —— 颜色 + 形状双通道区分类别，不只靠颜色
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)

DPI = 200


# ----------------------------------------------------------------------
# 中文字体
# ----------------------------------------------------------------------
_CJK = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti",
        "Songti SC", "Arial Unicode MS"]
_avail = {f.name for f in fm.fontManager.ttflist}
CJK = next((f for f in _CJK if f in _avail), None)
if CJK is None:
    raise RuntimeError("未找到中文字体")
FONT_RC = {"font.sans-serif": [CJK, "DejaVu Sans"],
           "font.family": "sans-serif",
           "axes.unicode_minus": False}
plt.rcParams.update(FONT_RC)
plt.rcParams.update({"figure.dpi": DPI, "savefig.dpi": DPI})


# ----------------------------------------------------------------------
# 视觉编码规范（定性类别：颜色 + 形状双通道）
# ----------------------------------------------------------------------
# 分类色板：定性类别，不使用任何连续渐变或彩虹色
PALETTE = {
    "healthy":   "#2B5C8F",   # 深蓝
    "overfit":   "#D95F02",   # 橙
    "underfit":  "#7570B3",   # 紫
    "plateau":   "#1B9E77",   # 绿
    "diverging": "#C0392B",   # 红
}
# 冗余编码的形状通道
MARKERS = {
    "healthy":   "o",
    "overfit":   "s",
    "underfit":  "^",
    "plateau":   "D",
    "diverging": "X",
}
CN = {
    "healthy":   "正常收敛",
    "overfit":   "过拟合",
    "underfit":  "欠拟合",
    "plateau":   "平台期",
    "diverging": "发散",
}
ORDER = ["healthy", "overfit", "underfit", "plateau", "diverging"]


def load():
    runs = pd.read_csv(os.path.join(DATA, "runs.csv"))
    curves = pd.read_csv(os.path.join(DATA, "curves.csv"))
    return runs, curves


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}")


def finish(ax, xlabel=None, ylabel=None, title=None):
    """统一的降噪处理：去边框、淡网格、标题左对齐。"""
    # 保险：任何 style/theme 切换都可能覆盖字体，这里重新灌回中文字体
    plt.rcParams.update(FONT_RC)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color="#333333")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#333333")
    if title:
        ax.set_title(title, loc="left", fontsize=12.5, color="#1A1A1A", pad=10)
    ax.tick_params(labelsize=9, colors="#555555", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CCCCCC")


# ======================================================================
# 图 1：平行坐标图 —— 超参空间 → 性能指标的映射
# ======================================================================
def fig1_parallel(runs: pd.DataFrame, n_show: int = 40):
    """
    平行坐标图：每个轴是一个维度，每条折线是一个 run。

    维度分三段（这是本图的核心设计逻辑）：
        ① 超参段  —— 模型/优化器怎么配的
        ② 过程段  —— 训练过程中发生了什么（梯度、损失增长）
        ③ 结果段  —— 最终表现如何（准确率、泛化差距）

    按 fault_mode 分组上色 + 形状双通道冗余编码。
    """
    # 选维度：超参段 4 个 + 过程段 2 个 + 结果段 3 个 = 9 轴
    axes_spec = [
        ("lr",            "学习率 lr",              "log10(lr)"),
        ("hidden_width",  "隐藏层宽度",              "神经元数"),
        ("n_train",       "训练样本数",              "样本条数"),
        ("label_noise",   "标签噪声比例",            "比例"),
        ("max_grad_norm", "最大梯度范数",            "log10(‖g‖)"),
        ("loss_growth_last5", "末 5 轮损失增长",      "Δloss"),
        ("final_val_acc", "验证准确率",              "准确率"),
        ("gap_at_best",   "泛化差距 (train-val)",    "Δacc"),
        ("final_train_acc", "训练准确率",            "准确率"),
    ]

    df = runs.copy()
    # 变换：对数维度取 log10；发散的 run 其 max_grad_norm 为 NaN
    df["max_grad_norm"] = df["max_grad_norm"].replace([np.inf, -np.inf], np.nan)
    df["lr_log10"] = np.log10(df["lr"])
    df["grad_log10"] = np.log10(df["max_grad_norm"].clip(lower=1e-3))

    # 每轴归一化到 [0,1]，用于定位；原始值用于标注。
    # ⚠️ 关键：**只用非发散 run 定标**。
    # 发散 run 的指标是 NaN 或极端值（如 loss_growth 达 2.5e+10），
    # 若参与定标会把整根色阶的尺子拉坏，所有正常 run 被压成一条线。
    cols = ["lr_log10", "hidden_width", "n_train", "label_noise",
            "grad_log10", "loss_growth_last5", "final_val_acc",
            "gap_at_best", "final_train_acc"]
    scale_pool = df[df["fault_mode"] != "diverging"]
    norm = pd.DataFrame(index=df.index)
    for c in cols:
        lo, hi = scale_pool[c].min(), scale_pool[c].max()
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            norm[c] = 0.5
        else:
            norm[c] = (df[c] - lo) / (hi - lo)
        # 超出定标范围的值裁剪到 [0,1]，避免折线冲出画布
        norm[c] = norm[c].clip(0.0, 1.0)
    # 发散的 run：过程维度不可用，置 NaN → 折线在过程段断开（正确表达「不可测」）
    norm.loc[df["fault_mode"] == "diverging", ["grad_log10", "loss_growth_last5"]] = np.nan

    # 抽样：每个故障类别最多 n_show 条，保证小类别不被淹没。
    # 不用 groupby.apply —— pandas 3.x 下 apply 的结果列不稳定，这里显式 concat。
    picks = []
    for mode in ORDER:
        g = df[df["fault_mode"] == mode]
        if len(g) == 0:
            continue
        picks.append(g.sample(min(len(g), n_show), random_state=7))
    sub = pd.concat(picks).sort_index()
    snorm = norm.loc[sub.index]

    fig, ax = plt.subplots(figsize=(13.2, 7.4))

    # 画布底色
    ax.set_facecolor("#FCFCFD")

    # 先画正常（低透明度，作为背景纹理），再画故障（高可见度，作为主角）。
    # 60 条线同时高亮会互相淹没 —— 用透明度分层建立视觉层级。
    for mode in ORDER:
        if mode == "diverging":
            continue
        m = sub["fault_mode"] == mode
        if not m.any():
            continue
        alpha = 0.32 if mode == "healthy" else 0.85
        lw = 1.0 if mode == "healthy" else 1.6
        for rid, (_, row) in zip(sub[m].index, sub[m].iterrows()):
            y = [snorm.loc[rid, c] for c in cols]
            ax.plot(range(len(cols)), y, color=PALETTE[mode], lw=lw,
                    alpha=alpha, marker=MARKERS[mode], markersize=3.4,
                    markevery=[0, len(cols) - 1], zorder=3)

    # 发散 run：**不画连线**，只在底部标记带标出各轴取值。
    # 理由：发散 run 的可观测信息是「这组超参会炸」，不是一个轨迹。
    # 若画连线，极端值（如 lr=3）会把折线甩到画布另一端，反而淹没正常样本。
    for rid, (_, row) in zip(sub.index, sub.iterrows()):
        if row["fault_mode"] != "diverging":
            continue
        for i, c in enumerate(["lr_log10", "hidden_width", "n_train", "label_noise"]):
            v = snorm.loc[rid, c]
            if not np.isfinite(v):
                continue
            ax.plot(i, -0.045, marker="X", color=PALETTE["diverging"],
                    markersize=7.0, zorder=6, clip_on=False)
    ax.text(-0.42, -0.045, "发散点：", ha="right", va="center", fontsize=9,
            color=PALETTE["diverging"], clip_on=False)

    # 轴
    for i, (key, cn, unit) in enumerate(axes_spec):
        ax.axvline(i, color="#E4E4E7", lw=1.0, zorder=1)
        ax.set_xticks(range(len(axes_spec)))
        ax.set_xticklabels([cn for _, cn, _ in axes_spec], fontsize=10, color="#27272A")
        # 每轴标注实测范围（用非发散池定标，与归一化尺度一致）
        raw = scale_pool[key]
        lo, hi = raw.min(), raw.max()
        if key in ("lr", "max_grad_norm"):
            rng_txt = f"{lo:.1e} ~ {hi:.1e}"
        elif key in ("label_noise",):
            rng_txt = f"{lo:.0%} ~ {hi:.0%}"
        else:
            rng_txt = f"{lo:.3g} ~ {hi:.3g}"
        ax.text(i, 1.035, rng_txt, ha="center", va="bottom",
                fontsize=8.2, color="#8A8A93", transform=ax.get_xaxis_transform())

    ax.set_ylim(-0.09, 1.06)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(axis="x", length=0, pad=8)

    # 分段标注（超参 / 过程 / 结果）
    for x0, x1, label in [(0, 3, "① 超参配置"), (3, 5, "② 训练过程"), (5, 8, "③ 最终结果")]:
        ax.text((x0 + x1) / 2 - 0.5, -0.135, label, ha="center", va="center",
                fontsize=10.5, color="#52525B", fontweight="bold",
                transform=ax.get_xaxis_transform())

    # 标题与副标题：分开两行，用 figure 级坐标避免与轴标签打架
    fig.text(0.035, 1.10, "超参空间 → 训练过程 → 最终表现：60 组 sweep 的平行坐标视图",
             fontsize=14.5, color="#1A1A1A", ha="left", va="bottom",
             transform=ax.transAxes, fontweight="bold")
    fig.text(0.035, 1.055,
             "每条折线 = 一次实验；按故障类型着色并用形状冗余区分；坐标轴已归一化，仅用于横向对齐比较",
             fontsize=9.5, color="#71717A", ha="left", va="bottom",
             transform=ax.transAxes)

    # 图例外置，5 类全在，不做硬截
    handles = []
    for m in ORDER:
        if m == "diverging":
            # 发散 run 在图中是底部标记，不是折线 —— 图例符号必须与图内一致
            handles.append(Line2D([0], [0], linestyle="none", marker="X",
                                  markersize=8, color=PALETTE[m],
                                  markeredgecolor="white", markeredgewidth=.5,
                                  label=f"{CN[m]}（{int((runs['fault_mode'] == m).sum())} 组）"))
        else:
            handles.append(Line2D([0], [0], color=PALETTE[m], lw=1.8,
                                  marker=MARKERS[m], markersize=6,
                                  markeredgecolor="white", markeredgewidth=.6,
                                  label=f"{CN[m]}（{int((runs['fault_mode'] == m).sum())} 组）"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.015, 1.0),
              title="故障类型（颜色 + 形状）", frameon=False, fontsize=9.5,
              title_fontsize=9.5, labelspacing=.75, handletextpad=.7)

    save(fig, "fig1_parallel_coordinates.png")


# ======================================================================
# 图 2：收敛轨迹叠加
# ======================================================================
def fig2_curves(runs: pd.DataFrame, curves: pd.DataFrame):
    """
    收敛轨迹对比图（双面板）。

    左：非发散 run 的损失轨迹，**线性刻度**，看清正常收敛区（loss 0~2）的细节。
    右：发散 run 的损失轨迹，**对数刻度**，看清爆炸的量级。

    为什么拆两个面板而不是用 symlog 挤在一起：
        symlog 会把正常区（10^0 附近）和发散区（10^11）压在同一根轴上，
        正常区的相对差异被完全抹平——恰恰丢掉了最有诊断价值的那部分信息。
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8))
    fig.subplots_adjust(top=0.80)
    # ⚠️ seaborn 的 set_theme 会整体覆盖 rcParams（含 font.sans-serif），
    #    切完必须把中文字体重新灌回去，否则中文全变方块。
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(FONT_RC)

    # ---- 左：非发散 run，线性刻度 ----
    ax = axes[0]
    ax.set_facecolor("#FCFCFD")
    # 部分发散（loss 曾冲高但回落）的 run 单独标注 —— 它们有诊断价值：
    # 「早期震荡后自愈」与「彻底发散」是两种不同的问题。
    peak = curves.groupby("run_id")["train_loss"].max()
    for mode in ORDER:
        if mode == "diverging":
            continue
        ids = runs[runs["fault_mode"] == mode]["run_id"].tolist()
        for rid in ids:
            c = curves[curves["run_id"] == rid]
            if c.empty:
                continue
            pk = peak.get(rid, 0.0)
            if np.isfinite(pk) and pk > 100:
                # 部分发散：单独用醒目样式
                ax.plot(c["epoch"], c["train_loss"], color=PALETTE[mode], lw=2.0,
                        alpha=0.95, ls=":", zorder=6)
            else:
                alpha = 0.28 if mode == "healthy" else 0.8
                lw = 1.0 if mode == "healthy" else 1.7
                ax.plot(c["epoch"], c["train_loss"], color=PALETTE[mode], lw=lw,
                        alpha=alpha, zorder=3)
    finish(ax, xlabel="训练轮次 epoch（轮）", ylabel="训练损失（nats，纵轴已截断）",
           title="非发散实验：损失收敛轨迹")
    ax.grid(True, color="#EDEDF0", lw=0.9)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.05, 5.0)
    # 截断提示 —— 不能让读者以为图被裁了而无说明。
    # 放在图外（上方面板标题下方），避免压住曲线。
    ax.annotate("纵轴上限截断于 5 nats；点线为「部分发散」run（loss 曾冲高但回落）",
                xy=(0.0, 1.02), xycoords="axes fraction", ha="left", va="bottom",
                fontsize=8.8, color="#8A8A93")

    # ---- 右：发散 run，对数刻度 ----
    ax = axes[1]
    ax.set_facecolor("#FCFCFD")
    for rid in runs[runs["fault_mode"] == "diverging"]["run_id"].tolist():
        c = curves[curves["run_id"] == rid]
        if c.empty:
            continue
        ax.plot(c["epoch"], c["train_loss"], color=PALETTE["diverging"], lw=2.0,
                alpha=0.85, zorder=5)
    finish(ax, xlabel="训练轮次 epoch（轮）", ylabel="训练损失（nats，对数刻度）",
           title="发散实验：损失爆炸轨迹")
    ax.set_yscale("log")
    ax.grid(True, color="#EDEDF0", lw=0.9)
    ax.set_axisbelow(True)

    handles = [Line2D([0], [0], color=PALETTE[m], lw=1.8, marker=MARKERS[m],
                      markersize=6, markeredgecolor="white", markeredgewidth=.6,
                      label=CN[m]) for m in ORDER]
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.015, 1.0),
                   title="故障类型（颜色 + 形状）", frameon=False, fontsize=9.5,
                   title_fontsize=9.5, labelspacing=.75, handletextpad=.7)

    fig.suptitle("收敛轨迹对比：正常收敛与发散爆炸在同一坐标尺度下不可共存",
                 x=0.065, ha="left", fontsize=14, color="#1A1A1A", y=1.03,
                 fontweight="bold")
    fig.text(0.065, 0.975,
             "左图用线性刻度保留正常区的细节，右图用对数刻度呈现发散的量级 —— "
             "合并为单一 symlog 轴会使正常区差异被抹平",
             fontsize=9.5, color="#71717A")
    save(fig, "fig2_loss_curves.png")


# ======================================================================
# 图 3：超参-指标相关性热图（发散色阶，0 为中性中心）
# ======================================================================
def fig3_corr(runs: pd.DataFrame):
    """
    相关性热图：超参与结果指标之间的 Pearson 相关系数。

    发散色阶：中性中心必须是 0，用 TwoSlopeNorm(vcenter=0)，
    vmin/vmax 取实测极值，不用随手取整的 [-1, 1]。
    """
    cols = ["lr", "hidden_width", "n_params", "n_train", "label_noise",
            "final_val_acc", "final_train_acc", "gap_at_best", "best_val_acc"]
    labels = ["学习率 lr", "隐藏层宽度", "参数量", "训练样本数", "标签噪声",
              "验证准确率", "训练准确率", "泛化差距", "最佳验证准确率"]

    sub = runs[runs["fault_mode"] != "diverging"].copy()   # 发散的 run 指标为 NaN
    corr = sub[cols].corr(method="pearson")
    # 对角线恒为 1，无信息量且占满深红 —— 置 NaN，让色阶聚焦于真实关联
    corr_diag = corr.copy()
    # pandas 3.x 的 .values 是只读视图，必须 .copy() 后再改
    arr = corr_diag.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(arr, np.nan)
    corr_diag = pd.DataFrame(arr, index=corr.index, columns=corr.columns)

    lo = float(np.nanmin(corr_diag.values))
    hi = float(np.nanmax(corr_diag.values))
    lim = max(abs(lo), abs(hi))

    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    fig.subplots_adjust(top=0.86)
    sns.heatmap(corr_diag, ax=ax, cmap="RdBu_r",
                norm=matplotlib.colors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                annot=True, fmt=".2f", annot_kws={"fontsize": 9},
                mask=corr_diag.isna(),
                linewidths=0.6, linecolor="white",
                cbar_kws={"label": "Pearson 相关系数（0 为中性中心）", "shrink": 0.80})

    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, rotation=0, fontsize=9.5)

    fig.text(0.02, 1.055, "超参与结果指标的相关性结构", fontsize=13.5,
             color="#1A1A1A", ha="left", va="bottom", fontweight="bold")
    fig.text(0.02, 1.012,
             f"基于 {len(sub)} 组非发散实验；色阶按实测极值 ±{lim:.2f} 对称，0 居中；对角线已隐去",
             fontsize=9.5, color="#71717A", ha="left", va="bottom")
    save(fig, "fig3_corr_heatmap.png")
    return corr


def main():
    runs, curves = load()
    print(f"载入 runs={runs.shape} curves={curves.shape}")
    print("生成图中 ...")
    fig1_parallel(runs)
    fig2_curves(runs, curves)
    fig3_corr(runs)
    print("完成")


if __name__ == "__main__":
    main()
