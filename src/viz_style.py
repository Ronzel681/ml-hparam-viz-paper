# -*- coding: utf-8 -*-
"""
课程图表样式模块（单一事实源）
==============================

所有论文图表都必须从这里取样式，不要在各自的绘图脚本里重复定义。
样式基准 = 课程《数据可视化与智能交互》正面示范
（见 ``证据包/after_*.png`` 与 ``证据包/build_charts.py``）。

课程正面示范的呈现层特征
------------------------
1. ``plt.style.use("ggplot")`` —— 浅灰画布 + 白色网格线，网格退到数据之下
2. 标题**左对齐**、小字号（12.5pt）、深灰（#1A1A1A），不居中不放大
3. 图例**外置到绘图区右侧**，不遮挡数据；类别一个不少，禁止 ``handles[:n]`` 硬截
4. 定性类别用**颜色 + 形状双通道**冗余编码，不靠单一颜色区分
5. 坐标轴标签带**单位**；发散色阶用 ``TwoSlopeNorm(vcenter=0)``，0 落在色带正中
6. 去掉 top / right 边框，left / bottom 淡化为 #CCCCCC
7. 存图 300 dpi、``bbox_inches="tight"``、``facecolor="white"``

注意
----
``plt.style.use`` / ``sns.set_theme`` 会**整体覆盖** rcParams（含中文字体），
所以每次切换样式后都必须调用 :func:`use_course_style` 把字体灌回去，
否则中文会变成方框。
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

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

# 论文正文与 README 都声称「300 dpi 静态图」，这里必须是 300，
# 早先 make_figs.py 用的是 200，与声称不符。
DPI = 300

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out")


def use_course_style() -> None:
    """切到课程正面示范的 ggplot 呈现层，并把中文字体灌回去。

    必须在任何绘图之前调用；``sns.set_theme`` 之后也要再调一次。
    """
    plt.style.use("ggplot")
    plt.rcParams.update(FONT_RC)
    plt.rcParams.update({"figure.dpi": DPI, "savefig.dpi": DPI})


def finish(ax, xlabel: str | None = None, ylabel: str | None = None,
           title: str | None = None) -> None:
    """统一的降噪收尾：左对齐小标题、淡边框、坐标轴标签带单位。

    与 ``证据包/build_charts.py`` 的 ``_finish()`` 逐参数一致。
    """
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


def save(fig, name: str, outdir: str | None = None) -> str:
    """存 300 dpi PNG。返回落盘路径。"""
    outdir = outdir or OUT
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}")
    return path


# ----------------------------------------------------------------------
# 定性类别的视觉编码：颜色 + 形状双通道（课程第 5 条验收标准）
# ----------------------------------------------------------------------
PALETTE = {
    "healthy":   "#2B5C8F",   # 深蓝
    "overfit":   "#D95F02",   # 橙
    "underfit":  "#7570B3",   # 紫
    "plateau":   "#1B9E77",   # 绿
    "diverging": "#C0392B",   # 红
}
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


def legend_outside(ax, handles, title: str, anchor_y: float = 1.0):
    """图例外置到绘图区右侧，不遮挡数据。

    课程第 4 条验收标准：类别一个不少，禁止 ``handles[:n]`` 硬截。
    """
    return ax.legend(handles=handles, loc="upper left",
                     bbox_to_anchor=(1.01, anchor_y),
                     title=title, frameon=False, fontsize=9.5,
                     title_fontsize=9.5, labelspacing=.55,
                     handletextpad=.5, borderaxespad=0)
