"""
生成图 5：大语言模型诊断智能体的五步工作流示意图。

对应论文第 4.5.2 节。流程取自课程《AI 辅助的数据大屏》课件的「证据阶梯」：
    发生什么 → 原因候选 → 人工核验 → 再行动

视觉约束（与全文一致）：
  * 定性类别用离散色板，不使用连续渐变
  * 颜色 + 位置双通道冗余编码
  * 两条硬约束（只建议不执行 / 失败自动回退）用高对比色单独标注
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "out" / "fig5_agent_workflow.png"
DPI = 300

# ---------------- 中文字体 ----------------
_CJK = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti",
        "Songti SC", "Arial Unicode MS"]
_avail = {f.name for f in fm.fontManager.ttflist}
CJK = next((f for f in _CJK if f in _avail), None)
if CJK is None:
    raise RuntimeError("未找到中文字体")
plt.rcParams.update({
    "font.sans-serif": [CJK, "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
})

INK = "#1A1A1A"
SUB = "#52525B"
MUTE = "#8A8A93"
LINE = "#D4D4D8"
BOX_FILL = "#F8FAFC"
BOX_EDGE = "#9CA3AF"
ACCENT = "#2B5C8F"
HARD_FILL = "#FEF3F2"
HARD_EDGE = "#C0392B"

# 五步：(编号, 标题, 说明, 证据阶梯阶段, 约束)
STEPS = [
    ("1", "规则前置筛选",
     "纯统计判据做确定性筛查，输出告警标志\n毫秒级，先于大模型判断送达",
     "发生什么",
     "不依赖外部服务\n始终在线"),
    ("2", "证据包构建",
     "超参配置 + 轨迹关键节点节选\n压缩输入，控制时延并降低抓错数值的概率",
     "发生什么",
     "证据必须\n可逐条核对"),
    ("3", "大模型结构化诊断",
     "强制 JSON 输出：类型 / 置信度 /\n证据链 / 疑似参数 / 调整建议",
     "原因候选",
     "标签集合封闭\n不断言因果"),
    ("4", "结论回写与规则印证",
     "解析失败或标签非法时回退规则基线\n智能体 / 规则 / 真值 三方并置",
     "人工核验",
     "自由文本不得\n进入结论区"),
    ("5", "人工确认后行动",
     "输出可执行建议：改哪个参数、往哪个方向改\n系统不提供任何自动执行入口",
     "再行动",
     "只建议\n不自主执行"),
]

HARD = [
    ("硬约束 1 · 只建议，不自主执行",
     "诊断结论不接入自动执行闭环，不自动终止训练、不自动改配置、不自动重启任务；"
     "是否采纳、何时采纳由人决定"),
    ("硬约束 2 · 失败自动回退",
     "外部模型服务不可用、返回格式非法或标签越界时，自动回退到规则基线并在界面标注来源，"
     "系统可用性不绑定于外部服务"),
]


def main():
    fig, ax = plt.subplots(figsize=(7.4, 9.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # 标题
    ax.text(4, 98.2, "大语言模型诊断智能体的五步工作流",
            fontsize=15, color=INK, fontweight="bold", ha="left", va="top")
    ax.text(4, 94.2,
            "实线箭头为信息流方向；右侧虚线框为该环节的约束条件；"
            "最右侧竖线对应课程课件的「证据阶梯」四阶段",
            fontsize=9.0, color=MUTE, ha="left", va="top")

    top, bottom = 89.0, 18.0
    n = len(STEPS)
    gap = 2.4
    h = (top - bottom - gap * (n - 1)) / n
    box_x, box_w = 8.0, 52.0
    note_x, note_w = 64.0, 22.0

    ys = []
    for i, (num, title, desc, stage, cons) in enumerate(STEPS):
        y = top - h - i * (h + gap)
        ys.append(y)
        is_hard = (i == n - 1)
        edge = HARD_EDGE if is_hard else BOX_EDGE
        fill = HARD_FILL if is_hard else BOX_FILL

        # 步骤框
        ax.add_patch(FancyBboxPatch(
            (box_x, y), box_w, h,
            boxstyle="round,pad=0,rounding_size=1.5",
            linewidth=1.8, edgecolor=edge, facecolor=fill, zorder=2))
        # 编号徽标（用圆角方块避免非等比坐标下变形）
        ax.add_patch(FancyBboxPatch(
            (box_x + 2.0, y + h / 2 - 3.1), 6.2, 6.2,
            boxstyle="round,pad=0,rounding_size=1.4",
            linewidth=0, facecolor=ACCENT, zorder=3))
        ax.text(box_x + 5.1, y + h / 2, num, color="white", fontsize=11.5,
                fontweight="bold", ha="center", va="center", zorder=4)
        # 标题
        ax.text(box_x + 10.0, y + h - 4.6, title, fontsize=11.6, color=INK,
                fontweight="bold", ha="left", va="center", zorder=4)
        # 说明
        ax.text(box_x + 10.0, y + h - 10.4, desc, fontsize=8.9, color=SUB,
                ha="left", va="center", zorder=4, linespacing=1.6)
        # 证据阶梯阶段标注
        ax.text(box_x + box_w - 2.2, y + h - 4.6, stage, fontsize=8.8,
                color=ACCENT, ha="right", va="center", zorder=4)

        # 右侧约束框
        ax.add_patch(FancyBboxPatch(
            (note_x, y + h * 0.14), note_w, h * 0.72,
            boxstyle="round,pad=0,rounding_size=1.3",
            linewidth=1.1, edgecolor=LINE, facecolor="#FFFFFF",
            linestyle=(0, (4, 3)), zorder=2))
        ax.text(note_x + note_w / 2, y + h * 0.5, cons, fontsize=8.6,
                color="#6B7280", ha="center", va="center", zorder=4,
                linespacing=1.65)
        ax.plot([box_x + box_w, note_x], [y + h / 2, y + h / 2],
                color=LINE, linewidth=1.0, linestyle=(0, (3, 3)), zorder=1)

    # 流程箭头
    for i in range(n - 1):
        ax.add_patch(FancyArrowPatch(
            (box_x + 5.1, ys[i]), (box_x + 5.1, ys[i + 1] + h + 0.3),
            arrowstyle="-|>", mutation_scale=12,
            linewidth=1.5, color="#6B7280", zorder=3))

    # 最右侧：证据阶梯竖轴
    rail_x = note_x + note_w + 2.6
    ax.plot([rail_x, rail_x], [ys[-1] + h * 0.5, ys[0] + h * 0.5],
            color=ACCENT, linewidth=1.6, zorder=1)
    for yy in (ys[0] + h * 0.5, ys[-1] + h * 0.5):
        ax.plot([rail_x - 0.7, rail_x + 0.7], [yy, yy],
                color=ACCENT, linewidth=1.6, zorder=1)
    ax.text(rail_x + 2.4, (ys[0] + ys[-1]) / 2 + h * 0.5,
            "证\n据\n阶\n梯", fontsize=10.2, color=ACCENT, ha="left",
            va="center", fontweight="bold", linespacing=1.5)

    # 底部：两条硬约束（整行堆叠，不重叠）
    for i, (label, txt) in enumerate(HARD):
        y = 10.0 - i * 6.4
        ax.add_patch(FancyBboxPatch(
            (box_x, y), note_x + note_w - box_x, 5.4,
            boxstyle="round,pad=0,rounding_size=1.1",
            linewidth=1.3, edgecolor=HARD_EDGE, facecolor=HARD_FILL, zorder=2))
        ax.text(box_x + 2.0, y + 3.6, label, fontsize=9.0, color=HARD_EDGE,
                fontweight="bold", ha="left", va="center", zorder=3)
        ax.text(box_x + 2.0, y + 1.5, txt, fontsize=7.9, color="#7A2E28",
                ha="left", va="center", zorder=3)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor="white")
    print(f"图 5 -> {OUT}")


if __name__ == "__main__":
    main()
