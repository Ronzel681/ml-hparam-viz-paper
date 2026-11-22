#!/bin/bash
# 提示词消融完整评测：v1 与 v2 各跑一遍全量 60 组
# 两组必须用同一批实验（runs.csv 全量），保证严格可比。
set -e
cd "$(dirname "$0")"
PY=/opt/anaconda3/envs/mapper-py312/bin/python

echo "=== v1（描述式提示词）==="
$PY -u eval_agent.py --prompt v1 --out agent_eval_v1

echo
echo "=== v2（合取条件 + 数值门槛）==="
$PY -u eval_agent.py --prompt v2 --out agent_eval_v2

echo
echo "=== 分歧归因分析 ==="
$PY -u analyze_disagreement.py --eval agent_eval_v2 > /dev/null
$PY -u analyze_disagreement.py --eval agent_eval_v1 > /dev/null

echo
echo "=== 消融对比 ==="
$PY -u compare_prompts.py --v1 agent_eval_v1 --v2 agent_eval_v2
