#!/usr/bin/env bash
# Scene Graphs 双臂 E2E — 摘自 scripts/run_scene_graphs_e2e_two_arm.sh
OUT_ROOT="${OUT_ROOT:-../experiments/runs/scene_graphs_e2e}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd MixRAG-main
bash scripts/run_scene_graphs_e2e_two_arm.sh
