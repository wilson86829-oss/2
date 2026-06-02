#!/usr/bin/env bash
# Two-arm scene_graphs end-to-end train.py (baseline vs locked hyper mainline).
# Run sequentially to limit GPU/disk contention. From MixRAG-main:
#   bash scripts/run_scene_graphs_e2e_two_arm.sh
#
# Output root (CSV + checkpoint_best.pth per run):
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/MixRAG-experiment-runs/scene_graphs_e2e_20260215}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PY:-/root/miniconda3/envs/MixRAG/bin/python}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
mkdir -p "$OUT_ROOT"

COMMON=(
  --dataset scene_graphs
  --batch_size 4
  --eval_batch_size 8
  --gnn_k 4
  --model_name graph_llm
  --llm_model_name 7b
  --llm_frozen True
  --output_dir "$OUT_ROOT"
  --num_epochs 10
  --patience 2
  --lr 1e-5
  --wd 0.05
  --grad_steps 2
  --max_txt_len 512
  --max_new_tokens 32
)

run_one () {
  local tag="$1"
  shift
  local logf="$OUT_ROOT/train_${tag}.log"
  echo "=== START $tag log=$logf ==="
  "$PY" train.py "$@" 2>&1 | tee "$logf"
  echo "=== END $tag ==="
  # Optional: free disk after extracting Test Acc from log
  # rm -f "$OUT_ROOT/scene_graphs/"*_seed*_checkpoint_best.pth
}

# A baseline seed 0
run_one bl_s0 "${COMMON[@]}" --seed 0 \
  --hypermixrag_preset baseline \
  --expert2_repair_mode none

# B hyper seed 0
run_one hyper_s0 "${COMMON[@]}" --seed 0 \
  --hypermixrag_preset paper_track \
  --expert2_repair_mode e2_low_align_fallback \
  --expert2_fallback_max_beta 0.38 \
  --expert2_fallback_h_ref 12 \
  --expert2_fallback_m_ref 12 \
  --expert2_hyperedge_match_mode relation_aware \
  --expert2_fallback_d_ref 16

# C baseline seed 1
run_one bl_s1 "${COMMON[@]}" --seed 1 \
  --hypermixrag_preset baseline \
  --expert2_repair_mode none

# D hyper seed 1
run_one hyper_s1 "${COMMON[@]}" --seed 1 \
  --hypermixrag_preset paper_track \
  --expert2_repair_mode e2_low_align_fallback \
  --expert2_fallback_max_beta 0.38 \
  --expert2_fallback_h_ref 12 \
  --expert2_fallback_m_ref 12 \
  --expert2_hyperedge_match_mode relation_aware \
  --expert2_fallback_d_ref 16

# E/F seed 2 — uncomment after Phase-3 decision
# run_one bl_s2 "${COMMON[@]}" --seed 2 --hypermixrag_preset baseline --expert2_repair_mode none
# run_one hyper_s2 "${COMMON[@]}" --seed 2 --hypermixrag_preset paper_track \
#   --expert2_repair_mode e2_low_align_fallback --expert2_fallback_max_beta 0.38 \
#   --expert2_fallback_h_ref 12 --expert2_fallback_m_ref 12 \
#   --expert2_hyperedge_match_mode relation_aware --expert2_fallback_d_ref 16

echo "Done. Grep Test Acc: grep 'Test Acc' $OUT_ROOT/train_*.log"
echo "CSV paths printed in each log as path: ..."
