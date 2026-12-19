#!/usr/bin/env bash
# loop.sh —— 迭代闭环 · 一键日巡（纯 CPU，不碰 GPU、不碰模型目录、不碰状态库插件）
#   用法:  bash loop.sh [预估耗时秒数]
#   干的事: 备份账本 → 自评(红线+评估标尺) → 无效产出审计 → 出今日议程 → 告诉你下一步从哪开始
set -euo pipefail
cd "$(dirname "$0")"

STAMP=$(date +%Y%m%d-%H%M%S)
TODAY=$(date +%Y%m%d)
EST="${1:-60}"

echo "=============================================================="
echo " 迭代闭环日巡  $STAMP"
echo "=============================================================="

# 0. 备份（改前备份是铁律；账本只追加，但也留一份）
mkdir -p backups
if [ -f evolve-ledger.jsonl ]; then
  cp -a evolve-ledger.jsonl "backups/evolve-ledger-$STAMP.jsonl"
  echo "[0] 账本已备份 -> backups/evolve-ledger-$STAMP.jsonl"
fi
if [ -f "agenda-$TODAY.json" ]; then
  cp -a "agenda-$TODAY.json" "backups/agenda-$TODAY-$STAMP.json"
fi

echo
echo "[1/3] 自评：红线（基座/只读基线）+ 评估标尺里能真跑的指标"
python3 selfeval.py --tag "daily-$STAMP" --est-s "$EST"

echo
echo "[2/3] 无效产出审计：上一份议程的产物落地了没"
python3 agenda.py --check || true

echo
echo "[3/3] 今日议程（没客观判据的条目进不来）"
python3 agenda.py

echo
echo "=============================================================="
echo " 下一步（照这个做，别自己加戏）"
echo "  1) 拿议程第 1 条，按它的 how 动手"
echo "  2) 动完往 evolve-ledger.jsonl 追加一行 kind=experiment："
echo "     {id, kind, hypothesis, change, before, after, metric, artifact, sources, est_s, actual_s, verdict}"
echo "  3) 再跑一次 bash loop.sh —— 分数没涨 / 产物没落地，就记回退，不许当成功"
echo "  4) GPU 解禁后第一件事：把 ruler-v1 里 M5/M6 两个'待跑'跑成真数字"
echo "=============================================================="
