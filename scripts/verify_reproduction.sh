#!/usr/bin/env bash
# 校验复现所需的关键文件是否存在
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ERR=0

check() {
  if [ -e "$1" ]; then
    echo "  [OK] $2"
  else
    echo "  [MISSING] $2 — $1"
    ERR=$((ERR + 1))
  fi
}

echo "=== 源代码 ==="
check "$ROOT/MixRAG-main/train.py" "train.py"
check "$ROOT/MixRAG-main/src/model/gnn.py" "gnn.py"
check "$ROOT/MixRAG-main/scripts/run_scene_graphs_e2e_two_arm.sh" "E2E script"

echo "=== 数据 split ==="
check "$ROOT/MixRAG-main/dataset/scene_graphs/split_official_train4096_val1024_rng0/train_indices.txt" "official split"

echo "=== 模型权重（需自行下载）==="
check "$ROOT/MixRAG-main/src/model/Llama-2-7b-hf/config.json" "Llama-2-7b-hf"
check "$ROOT/MixRAG-main/src/model/all-roberta-large-v1/config.json" "all-roberta-large-v1"

echo "=== 预处理数据（可重新生成或从外部恢复）==="
if [ -d "$ROOT/MixRAG-main/dataset/scene_graphs/cached_graphs" ]; then
  echo "  [OK] scene_graphs cached_graphs 存在"
else
  echo "  [WARN] scene_graphs cached_graphs 缺失 — 需 preprocess 或外部下载"
fi

echo "=== 实验归档 ==="
check "$ROOT/experiments/manifests/experiment_index.yaml" "experiment index (运行 prepare_github_upload.sh 生成)"
CSV_COUNT=$(find "$ROOT/experiments/results" -name '*.csv' 2>/dev/null | wc -l)
echo "  归档 CSV 数量: $CSV_COUNT"

echo ""
if [ "$ERR" -gt 0 ]; then
  echo "缺少 $ERR 项必需文件，请按 REPRODUCTION.md 补充。"
  exit 1
else
  echo "核心文件检查通过。"
fi
