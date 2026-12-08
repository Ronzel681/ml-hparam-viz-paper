# -*- coding: utf-8 -*-
"""
交互式训练监控与智能诊断系统（Dash 应用）
=========================================

第 4 章「可视化设计与系统实现」的工程本体。三个联动视图 + 一个智能体面板：

    ① 总览：平行坐标图（超参空间 → 结果），点击某条折线选中该 run
    ② 详情：该 run 的训练/验证曲线 + 指标卡 + 逐 epoch 表
    ③ 智能体：一键触发 LLM 诊断，展示结构化诊断（类型/置信度/证据/建议）
    ④ 对照：智能体结论 vs 规则基线 vs 参考标签（评估面板）

交互设计原则（对应课程「AI 辅助的数据大屏」课件）：
    · 结论必须附带来源与依据（evidence 逐条可核对到具体 epoch）
    · 智能体只给建议，不自主执行 —— 界面明确区分「AI 判断」与「人工确认」
    · 异常预警 ≠ 根因证明：诊断结果标注置信度，允许人工推翻

运行：
    python app.py                # http://127.0.0.1:8050
    python app.py --port 8051
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dash_table, dcc, html, no_update

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import FAULT_CN, LLMBackend, diagnose_run, rule_diagnose  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# 与静态图一致的视觉编码（定性类别：颜色 + 形状双通道）
PALETTE = {
    "healthy":   "#2B5C8F",
    "overfit":   "#D95F02",
    "underfit":  "#7570B3",
    "plateau":   "#1B9E77",
    "diverging": "#C0392B",
}
SYMBOLS = {
    "healthy": "circle", "overfit": "square", "underfit": "triangle-up",
    "plateau": "diamond", "diverging": "x",
}
ORDER = ["healthy", "overfit", "underfit", "plateau", "diverging"]

# 状态栏配色
STATE_COLORS = {
    "matched": "#16A34A",      # 智能体与参考标签一致
    "mismatch": "#DC2626",     # 不一致
    "unknown": "#9CA3AF",
}

FONT = '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif'


# ----------------------------------------------------------------------
# 数据加载与预处理
# ----------------------------------------------------------------------
class Store:
    """一次性加载 + 预处理，避免每个回调都重读 CSV。"""

    def __init__(self):
        self.runs = pd.read_csv(os.path.join(DATA, "runs.csv"))
        self.curves = pd.read_csv(os.path.join(DATA, "curves.csv"))
        self._prepare()

    def _prepare(self):
        r = self.runs
        # 派生列：供平行坐标与筛选用
        r["gap_final"] = r["final_gap"] if "final_gap" in r.columns else (
            r["final_train_acc"] - r["final_val_acc"])
        r["lr_log10"] = np.log10(r["lr"])
        r["grad_log10"] = np.log10(
            r["max_grad_norm"].replace([np.inf, -np.inf], np.nan).clip(lower=1e-3))
        r["loss_peak_log10"] = np.log10(r["loss_peak"].clip(lower=1e-3))
        # 供筛选用的数值列
        r["is_diverged"] = r["diverged"].astype(bool)

    def run(self, rid: str) -> dict:
        m = self.runs[self.runs["run_id"] == rid]
        return m.iloc[0].to_dict() if len(m) else {}

    def curve(self, rid: str) -> pd.DataFrame:
        c = self.curves[self.curves["run_id"] == rid].sort_values("epoch")
        return c.reset_index(drop=True)


STORE = Store()


# ----------------------------------------------------------------------
# 平行坐标图
# ----------------------------------------------------------------------
def build_parallel_figure(runs: pd.DataFrame, selected: str | None = None) -> go.Figure:
    """
    平行坐标图（Plotly 版，支持框选与点击）。

    与静态图的关键差异：归一化定标**只用非发散样本**，发散 run 的过程维度
    置空 —— 否则发散 run 的极端值会把色阶尺子拉坏，正常 run 被压成一条线。
    """
    pool = runs[runs["fault_mode"] != "diverging"]
    dims = [
        ("lr_log10", "学习率 lr (log10)", "超参"),
        ("hidden_width", "隐藏层宽度", "超参"),
        ("n_train", "训练样本数", "超参"),
        ("label_noise", "标签噪声比例", "超参"),
        ("grad_log10", "最大梯度范数 (log10)", "过程"),
        ("loss_growth_last5", "末 5 轮损失增长", "过程"),
        ("final_val_acc", "验证准确率", "结果"),
        ("gap_final", "泛化差距 (train-val)", "结果"),
        ("final_train_acc", "训练准确率", "结果"),
    ]
    cols = [d[0] for d in dims]

    # 归一化（定标池 = 非发散样本）
    norm = pd.DataFrame(index=runs.index)
    for c in cols:
        lo, hi = pool[c].min(), pool[c].max()
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            norm[c] = 0.5
        else:
            norm[c] = (runs[c] - lo) / (hi - lo)
        norm[c] = norm[c].clip(0, 1)
    # 发散 run 的过程维度不可测
    norm.loc[runs["fault_mode"] == "diverging", ["grad_log10", "loss_growth_last5"]] = np.nan

    fig = go.Figure()
    for mode in ORDER:
        sub = runs[runs["fault_mode"] == mode]
        if not len(sub):
            continue
        for idx, row in sub.iterrows():
            y = [norm.loc[idx, c] for c in cols]
            is_sel = (selected == row["run_id"])
            fig.add_trace(go.Scatter(
                x=list(range(len(cols))), y=y, mode="lines+markers",
                name=mode,
                legendgroup=mode, showlegend=False,
                line=dict(color=PALETTE[mode], width=3.2 if is_sel else 1.1),
                marker=dict(color=PALETTE[mode], size=6 if is_sel else 3,
                            symbol=SYMBOLS[mode]),
                opacity=1.0 if is_sel else (0.35 if mode == "healthy" else 0.72),
                customdata=[[row["run_id"], FAULT_CN.get(mode, mode)]] * len(cols),
                hovertemplate=("<b>%{customdata[0]}</b><br>参考标签：%{customdata[1]}"
                               "<br>维度值：%{y:.3f}<extra></extra>"),
            ))

    fig.update_layout(
        title=dict(text="超参空间 → 训练过程 → 最终表现（点击折线选中实验）",
                   font=dict(size=15, family=FONT), x=0.01, xanchor="left"),
        margin=dict(l=40, r=40, t=70, b=40),
        height=460,
        font=dict(family=FONT, size=12),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FCFCFD",
        showlegend=False,
        hovermode="closest",
    )
    # 轴标签 + 实测范围
    ticktext, tickvals = [], []
    for i, (key, label, group) in enumerate(dims):
        fig.add_vline(x=i, line=dict(color="#E4E4E7", width=1))
        tickvals.append(i)
        lo, hi = pool[key].min(), pool[key].max()
        rng = f"{lo:.2g} ~ {hi:.2g}"
        ticktext.append(f"{label}<br><span style='font-size:9px;color:#8A8A93'>{rng}</span>")
    fig.update_xaxes(tickvals=tickvals, ticktext=ticktext, showgrid=False,
                     zeroline=False, linecolor="#CCCCCC", ticks="")
    fig.update_yaxes(showgrid=True, gridcolor="#F0F0F2", zeroline=False,
                     range=[-0.05, 1.05], showticklabels=False, ticks="")
    return fig


# ----------------------------------------------------------------------
# 曲线图
# ----------------------------------------------------------------------
def build_curve_figure(curve: pd.DataFrame, rid: str, fault: str) -> go.Figure:
    fig = go.Figure()
    if not len(curve):
        return fig

    color = PALETTE.get(fault, "#2B5C8F")

    # 发散 run：单独标记发散点
    finite = curve[curve["train_loss"].notna()]
    if len(finite):
        fig.add_trace(go.Scatter(
            x=finite["epoch"], y=finite["train_loss"], name="训练损失",
            mode="lines", line=dict(color=color, width=2.2),
            hovertemplate="epoch %{x}<br>train_loss=%{y:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=finite["epoch"], y=finite["val_loss"], name="验证损失",
            mode="lines", line=dict(color=color, width=2.0, dash="dash"),
            hovertemplate="epoch %{x}<br>val_loss=%{y:.4f}<extra></extra>"))

    diverged_rows = curve[curve["train_loss"].isna()]
    if len(diverged_rows):
        fig.add_trace(go.Scatter(
            x=diverged_rows["epoch"], y=[1e6] * len(diverged_rows),
            name="发散中断", mode="markers+text",
            marker=dict(color=PALETTE["diverging"], size=13, symbol="x"),
            text=["训练中断"] * len(diverged_rows),
            textposition="top center",
            hovertemplate="epoch %{x}<br>梯度爆炸，训练中断<extra></extra>"))

    # 泛化差距（末轮）参考线
    if len(finite):
        gap = STORE.runs[STORE.runs["run_id"] == rid]["gap_final"]
        if len(gap) and np.isfinite(gap.iloc[0]):
            fig.add_annotation(
                x=1, y=1.12, xref="paper", yref="paper", xanchor="right",
                text=f"末轮泛化差距 = {gap.iloc[0]:+.3f}",
                showarrow=False, font=dict(size=11, color="#52525B", family=FONT))

    fig.update_layout(
        # 标题必须显式给 y/yanchor：留 auto 时 plotly 会把它顶到 SVG 上沿之外，
        # 中文标题的上半截会被裁掉（实测截图可见）。同时把上边距加大到 78，
        # 让标题、图例、泛化差距标注三者在顶部各占一行而不互相挤压。
        title=dict(text=f"{rid} 的收敛轨迹（{FAULT_CN.get(fault, fault)}）",
                   font=dict(size=14, family=FONT), x=0.01, xanchor="left",
                   y=0.95, yanchor="top"),
        xaxis=dict(title="训练轮次 epoch（轮）", gridcolor="#F0F0F2", zeroline=False),
        yaxis=dict(title="损失（nats）", gridcolor="#F0F0F2", zeroline=False,
                   type="log" if (len(finite) and finite["train_loss"].max() > 100) else "linear"),
        margin=dict(l=60, r=30, t=78, b=50), height=380,
        font=dict(family=FONT, size=12),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FCFCFD",
        # 图例靠左：右上角已被「末轮泛化差距」标注占用，两者不能重叠
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


# ----------------------------------------------------------------------
# 样式
# ----------------------------------------------------------------------
CSS = """
body { font-family: "PingFang SC", "Hiragino Sans GB", sans-serif;
       background: #F8FAFC; margin: 0; }
.container { max-width: 1500px; margin: 0 auto; padding: 18px 22px 40px; }
.title-bar { display:flex; align-items:baseline; gap:14px; margin-bottom:4px; }
h1 { font-size:21px; margin:0; color:#0F172A; letter-spacing:.2px; }
.subtitle { font-size:12.5px; color:#64748B; }
.card { background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;
        padding:16px 18px; margin-bottom:16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }
.card h2 { font-size:14.5px; margin:0 0 4px; color:#0F172A; }
.card .desc { font-size:12px; color:#64748B; margin-bottom:10px; }
.grid2 { display:grid; grid-template-columns: 1fr 1fr; gap:16px; }
.kpis { display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin-bottom:14px; }
.kpi { background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:9px 11px; }
.kpi .k { font-size:11px; color:#64748B; margin-bottom:3px; }
.kpi .v { font-size:16px; color:#0F172A; font-variant-numeric:tabular-nums; }
.badge { display:inline-block; padding:2px 9px; border-radius:11px;
         font-size:12px; font-weight:600; color:#fff; }
.btn { background:#2B5C8F; color:#fff; border:none; border-radius:7px;
       padding:8px 17px; font-size:13px; cursor:pointer; font-family:inherit; }
.btn:hover { background:#24486E; }
.btn:disabled { background:#94A3B8; cursor:not-allowed; }
.ev { background:#F8FAFC; border-left:3px solid #2B5C8F; padding:8px 12px;
      margin-bottom:7px; border-radius:0 6px 6px 0; font-size:12.5px; color:#334155; }
.ev b { color:#0F172A; }
.sugg { background:#F0FDF4; border:1px solid #BBF7D0; border-radius:8px;
        padding:11px 13px; font-size:12.5px; color:#14532D; margin-top:8px; }
.note { background:#FEFCE8; border:1px solid #FDE68A; border-radius:8px;
        padding:10px 13px; font-size:12px; color:#713F12; margin-top:10px; }
.cmp { font-size:12.5px; }
.cmp td { padding:6px 9px; border-bottom:1px solid #F1F5F9; }
.lgd { display:flex; gap:16px; flex-wrap:wrap; margin-top:8px; font-size:12px; color:#475569; }
.lgd span { display:inline-flex; align-items:center; gap:6px; }
.dot { width:11px; height:11px; border-radius:50%; display:inline-block; }
.legend-box { border:1px solid #E2E8F0; border-radius:8px; padding:10px 14px; background:#F8FAFC; }
table.dt { font-size:12px; }
.small { font-size:11.5px; color:#64748B; }
"""

FAULT_Badge = html.Div


def badge(mode: str, text: str | None = None) -> html.Div:
    children = [
        html.Span(FAULT_CN.get(mode, mode), style={
            "backgroundColor": PALETTE.get(mode, "#64748B"), "color": "white",
            "padding": "2px 9px", "borderRadius": "11px",
            "fontSize": "12px", "fontWeight": "600", "display": "inline-block"}),
    ]
    # text 为 None 时不要渲染出字面量 "None"
    if text:
        children.append(html.Span(f"  {text}", style={
            "fontSize": "12px", "color": "#64748B"}))
    return html.Div(children)


# ----------------------------------------------------------------------
# 应用
# ----------------------------------------------------------------------
def create_app() -> Dash:
    app = Dash(__name__, title="多维超参数可视化与辅助诊断系统")
    # ⚠️ CSS 变量早先只定义、从未注入：Dash 4.x 没有 html.Style，
    #    又没有 assets/ 目录，于是整个界面一直是浏览器的默认无样式外观
    #    （指标卡竖排、卡片无边框、图例压住曲线）。这里用 index_string
    #    把样式表注入 <head>，保持 CSS 仍是单一事实源。
    app.index_string = app.index_string.replace(
        "</head>", f"<style>\n{CSS}\n</style>\n</head>")
    app.layout = html.Div([
        dcc.Store(id="diag-store", data={}),
        dcc.Store(id="selected-run", data=None),

        html.Div([
            html.Div([
                html.H1("面向神经网络训练实验的多维超参数可视化与辅助诊断系统"),
                html.Div("《数据可视化与智能交互》期末论文 · 交互式系统",
                         className="subtitle"),
            ], className="title-bar"),
        ], className="card", style={"paddingBottom": "12px"}),

        # ---- ① 总览：平行坐标 ----
        html.Div([
            html.H2("① 总览 · 超参空间到结果的映射"),
            html.Div("每条折线是一次实验。按训练状态着色并用标记形状冗余区分；"
                     "坐标轴已归一化（范围标注在轴标签下方），仅用于横向对齐比较。"
                     "点击任意折线选中该实验。", className="desc"),
            dcc.Graph(id="parallel-fig", config={"displaylogo": False}),
            html.Div([
                html.Span([
                    html.Span(className="dot", style={"backgroundColor": PALETTE[m]}),
                    html.Span(f" {FAULT_CN[m]}", style={"marginLeft": "5px"}),
                ]) for m in ORDER
            ], className="lgd"),
        ], className="card"),

        # ---- 筛选 + ② 详情 ----
        html.Div([
            html.H2("② 实验详情"),
            html.Div("选择左侧折线，或用下方筛选器按训练状态与发散状态筛选。",
                     className="desc"),
            html.Div([
                html.Label("训练状态", style={"fontSize": "12px", "color": "#64748B",
                                              "marginRight": "6px"}),
                dcc.Dropdown(
                    id="filter-fault",
                    options=[{"label": FAULT_CN[m], "value": m} for m in ORDER],
                    value=[], multi=True,
                    placeholder="全部（不筛选）",
                    style={"width": "230px", "fontSize": "12.5px", "marginRight": "18px"}),
                html.Label("只看发散", style={"fontSize": "12px", "color": "#64748B",
                                              "marginRight": "6px"}),
                dcc.Checklist(id="filter-diverged",
                              options=[{"label": " 仅显示发散实验", "value": "only"}],
                              value=[], inline=True,
                              style={"fontSize": "12.5px"}),
            ], style={"display": "flex", "alignItems": "center",
                      "marginBottom": "12px"}),
            html.Div(id="run-summary"),
            html.Div([
                dcc.Graph(id="curve-fig", config={"displaylogo": False}),
            ]),
            html.Div([
                html.Div([
                    html.H3("逐 epoch 轨迹", style={"fontSize": "13px", "margin": "0 0 8px"}),
                    dash_table.DataTable(
                        id="curve-table",
                        columns=[
                            {"name": "epoch", "id": "epoch"},
                            {"name": "lr", "id": "lr"},
                            {"name": "train_loss", "id": "train_loss"},
                            {"name": "val_loss", "id": "val_loss"},
                            {"name": "train_acc", "id": "train_acc"},
                            {"name": "val_acc", "id": "val_acc"},
                            {"name": "梯度范数", "id": "grad_norm"},
                        ],
                        style_table={"overflowX": "auto"},
                        style_cell={"fontFamily": "SF Mono, Menlo, monospace",
                                    "fontSize": "11.5px", "padding": "5px 8px",
                                    "textAlign": "right"},
                        style_header={"fontFamily": FONT, "fontSize": "11.5px",
                                      "backgroundColor": "#F1F5F9",
                                      "fontWeight": "600"},
                        page_size=12,
                    ),
                ]),
            ]),
        ], className="card"),

        # ---- ③ 智能体 ----
        html.Div([
            html.H2("③ AI 智能体诊断"),
            html.Div("智能体读取该实验的完整指标序列与超参配置，"
                     "按「发生什么 → 可能原因 → 下一步验证」的结构输出结构化诊断。"
                     "诊断结论仅作建议，最终行动需人工确认。", className="desc"),
            html.Div([
                html.Button("触发智能体诊断", id="btn-diagnose", className="btn",
                            n_clicks=0, disabled=True),
                html.Span(id="diag-status", style={"marginLeft": "14px",
                                                  "fontSize": "12.5px",
                                                  "color": "#64748B"}),
            ], style={"marginBottom": "12px"}),
            html.Div(id="diag-panel"),
        ], className="card"),

        # ---- ④ 评估 ----
        html.Div([
            html.H2("④ 诊断对照 · 智能体 vs 规则基线 vs 参考标签"),
            html.Div("参考标签由训练结束后的实测指标按预定义判据生成（见 README「关键设计决策」）。"
                     "此面板用于展示两类诊断器在同一批实验上的表现差异。", className="desc"),
            html.Div(id="eval-panel"),
        ], className="card"),
    ], className="container")

    # ---------------- 回调 ----------------
    @app.callback(
        Output("selected-run", "data"),
        Output("run-summary", "children"),
        Output("curve-fig", "figure"),
        Output("curve-table", "data"),
        Output("btn-diagnose", "disabled"),
        Input("parallel-fig", "clickData"),
        Input("filter-fault", "value"),
        Input("filter-diverged", "value"),
        State("selected-run", "data"),
    )
    def on_select(click, faults, div_only, current):
        rid = current
        if click and click.get("points"):
            cd = click["points"][0].get("customdata")
            if cd:
                rid = cd[0][0] if isinstance(cd[0], (list, tuple)) else cd[0]

        # 筛选条件先收敛出候选集：原先只在 rid is None 时才用筛选结果，
        # 导致「已选中某实验后筛选器完全失效」——界面文案承诺的筛选功能
        # 实际不可用。改为：当前选中若不在候选集内，则改取候选集第一条。
        sub = STORE.runs
        if faults:
            sub = sub[sub["fault_mode"].isin(faults)]
        if div_only:
            sub = sub[sub["fault_mode"] == "diverging"]

        if rid is None or rid not in set(sub["run_id"]):
            rid = sub.iloc[0]["run_id"] if len(sub) else None

        if rid is None:
            return (None, html.Div("没有匹配的实验。", className="small"),
                    go.Figure(), [], True)

        row = STORE.run(rid)
        curve = STORE.curve(rid)
        fig = build_curve_figure(curve, rid, row.get("fault_mode", "healthy"))

        # 指标卡
        def kpi(k, v):
            return html.Div([html.Div(k, className="k"), html.Div(v, className="v")],
                            className="kpi")

        gap = row.get("gap_final", np.nan)
        summary = html.Div([
            html.Div([
                html.Div([html.Div("实验编号", className="k"),
                          html.Div(rid, className="v")], className="kpi"),
                html.Div([html.Div("参考标签（规则判定）", className="k"),
                          html.Div(badge(row.get("fault_mode", "")))], className="kpi"),
                html.Div([html.Div("学习率", className="k"),
                          html.Div(f"{row.get('lr', 0):.4g}", className="v")], className="kpi"),
                html.Div([html.Div("隐藏层结构", className="k"),
                          html.Div(str(row.get("hidden_spec", "")), className="v")], className="kpi"),
                html.Div([html.Div("末轮验证准确率", className="k"),
                          html.Div(f"{row.get('final_val_acc', float('nan')):.3f}",
                                   className="v")], className="kpi"),
                html.Div([html.Div("末轮泛化差距", className="k"),
                          html.Div(f"{gap:+.3f}" if np.isfinite(gap) else "—",
                                   className="v")], className="kpi"),
            ], className="kpis"),
            html.Div([
                f"参数量 {int(row.get('n_params', 0)):,}　|　"
                f"训练样本 {int(row.get('n_train', 0)):,}　|　"
                f"训练轮数 {int(row.get('epochs', 0))}（实际完成 {int(row.get('epochs_completed', 0))}）　|　"
                f"标签噪声 {row.get('label_noise', 0):.0%}　|　"
                f"调度 {row.get('lr_schedule', '')}　|　"
                f"随机种子 {int(row.get('seed', 0))}",
                html.Br(),
                html.Span(f"损失峰值 {row.get('loss_peak', float('nan')):.4g} nats"
                          if np.isfinite(row.get("loss_peak", np.nan)) else "损失峰值 NaN（发散）",
                          className="small"),
            ], className="small", style={"marginBottom": "10px"}),
        ])

        tdata = []
        for _, r in curve.iterrows():
            tdata.append({
                "epoch": int(r["epoch"]),
                "lr": round(float(r["lr"]), 6),
                "train_loss": None if not np.isfinite(r["train_loss"]) else round(float(r["train_loss"]), 5),
                "val_loss": None if not np.isfinite(r["val_loss"]) else round(float(r["val_loss"]), 5),
                "train_acc": None if not np.isfinite(r["train_acc"]) else round(float(r["train_acc"]), 4),
                "val_acc": None if not np.isfinite(r["val_acc"]) else round(float(r["val_acc"]), 4),
                "grad_norm": None if not np.isfinite(r["grad_norm"]) else f"{float(r['grad_norm']):.4g}",
            })

        return rid, summary, fig, tdata, False

    @app.callback(
        Output("parallel-fig", "figure"),
        Input("selected-run", "data"),
    )
    def on_parallel(selected):
        return build_parallel_figure(STORE.runs, selected)

    @app.callback(
        Output("diag-panel", "children"),
        Output("diag-status", "children"),
        Output("diag-store", "data"),
        Input("btn-diagnose", "n_clicks"),
        State("selected-run", "data"),
        State("diag-store", "data"),
        prevent_initial_call=True,
    )
    def on_diagnose(n_clicks, rid, store):
        if n_clicks is None or rid is None:
            return no_update, no_update, no_update
        row = STORE.run(rid)
        curve = STORE.curves
        res = diagnose_run(row, curve, backend=LLMBackend())
        store = dict(store or {})
        store[rid] = {k: v for k, v in res.items() if k != "raw"}
        store[rid]["raw"] = res.get("raw")

        truth = row.get("fault_mode")
        agree = res["diagnosis"] == truth
        rule = res.get("rule_baseline", "—")

        # 回退时结论来自规则基线而非模型：不能继续标成「AI 判断」。
        # 规则基线的 confidence 是手写常数（0.75～0.95），不是模型自报概率，一并说明。
        is_llm = res.get("source") == "llm"
        head_label = (f"AI 判断（置信度 {res['confidence']:.2f}）" if is_llm
                      else "规则基线（回退；置信度为规则预设常数，非模型自报）")
        head = html.Div([
            badge(res["diagnosis"], head_label),
            html.Span("　"),
            badge(truth, "参考标签（规则判定）"),
            html.Span("　"),
            html.Span([
                html.Span("规则基线：", style={"color": "#64748B"}),
                html.Span(FAULT_CN.get(rule, rule), style={"color": "#334155",
                                                             "fontWeight": "600"}),
            ], style={"fontSize": "12.5px"}),
            html.Span("　"),
            html.Span("✓ 与参考标签一致" if agree else "✗ 与参考标签不一致",
                      style={"color": STATE_COLORS["matched"] if agree else STATE_COLORS["mismatch"],
                             "fontWeight": "600", "fontSize": "12.5px"}),
        ], style={"marginBottom": "10px"})

        evs = [html.Div([html.B("· "), html.Span(e)], className="ev")
               for e in res.get("evidence", [])]

        sus = res.get("suspect_params") or []
        sug = html.Div([
            html.B("可执行建议："), html.Span(res.get("suggestion", "—")),
        ], className="sugg")

        meta = html.Div([
            html.Span(f"调用方式 {res.get('source')}　|　"
                      f"耗时 {res.get('latency', 0):.1f}s", className="small"),
        ], style={"marginTop": "8px"})

        if res.get("error"):
            meta = html.Div([
                html.Div(f"LLM 调用失败，已回退到规则诊断：{res['error']}",
                         className="note"),
                meta,
            ])

        panel = html.Div([
            head,
            html.Div([html.B("证据（可逐条核对到具体 epoch 与数值）")], style={
                "fontSize": "12.5px", "margin": "10px 0 7px", "color": "#0F172A"}),
            html.Div(evs) if evs else html.Div("（无）", className="small"),
            html.Div([
                html.B("怀疑的超参："),
                html.Span("、".join(str(s) for s in sus) if sus else "—"),
            ], style={"fontSize": "12.5px", "margin": "8px 0"}),
            sug,
            meta,
        ])
        status = (f"已诊断 {rid}　耗时 {res.get('latency', 0):.1f}s"
                  f"　来源 {res.get('source')}")
        return panel, status, store

    @app.callback(
        Output("eval-panel", "children"),
        Input("diag-store", "data"),
    )
    def on_eval(store):
        store = store or {}
        if not store:
            return html.Div("尚未触发任何诊断。点击上方「触发智能体诊断」"
                            "开始，系统会逐条记录并在此对比。", className="small")
        rows = []
        matched = 0
        for rid, res in store.items():
            truth = STORE.run(rid).get("fault_mode")
            ok = res.get("diagnosis") == truth
            matched += int(ok)
            rows.append(html.Tr([
                html.Td(rid),
                html.Td(FAULT_CN.get(truth, truth)),
                html.Td(FAULT_CN.get(res.get("diagnosis"), res.get("diagnosis"))),
                html.Td(FAULT_CN.get(res.get("rule_baseline", ""), res.get("rule_baseline", "—"))),
                html.Td(f"{res.get('confidence', 0):.2f}"),
                html.Td("✓" if ok else "✗",
                        style={"color": STATE_COLORS["matched"] if ok else STATE_COLORS["mismatch"],
                               "fontWeight": "700"}),
            ]))
        total = len(store)
        acc = matched / total if total else 0
        return html.Div([
            html.Div(f"已诊断 {total} 次实验，智能体与参考标签一致 "
                     f"{matched}/{total}（{acc:.0%}）",
                     style={"fontSize": "13px", "marginBottom": "8px"}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th("实验编号"), html.Th("参考标签"),
                    html.Th("智能体判断"), html.Th("规则基线"),
                    html.Th("置信度"), html.Th("一致"),
                ])),
                html.Tbody(rows),
            ], className="cmp", style={"width": "100%", "borderCollapse": "collapse"}),
            html.Div("说明：参考标签由训练结束后的实测指标按预定义判据生成，"
                     "并非人工标注；智能体与规则基线在同一批实验上对比。",
                     className="small", style={"marginTop": "8px"}),
        ])

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    app = create_app()
    print(f"启动交互系统：http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)
