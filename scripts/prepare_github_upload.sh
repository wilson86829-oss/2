#!/usr/bin/env bash
# 收集可上传 GitHub 的实验资产到 experiments/
# 用法: bash scripts/prepare_github_upload.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="$ROOT/experiments"
RUNS="$ROOT/MixRAG-experiment-runs"

mkdir -p "$EXP/manifests" "$EXP/results" "$EXP/summaries"

echo "==> [1/4] 复制评估 CSV"
find "$RUNS" -name "*.csv" -type f 2>/dev/null | while read -r f; do
  rel="${f#$RUNS/}"
  dest="$EXP/results/$rel"
  mkdir -p "$(dirname "$dest")"
  cp -n "$f" "$dest" 2>/dev/null || cp "$f" "$dest"
done
echo "    CSV 数量: $(find "$EXP/results" -name '*.csv' | wc -l)"

echo "==> [2/4] 复制实验摘要 txt"
for pattern in README_E2E.txt TUNE_SUMMARY.txt DETERMINISM*.txt FINAL_SUMMARY.txt \
               RANKING_AND_FULL.txt BV2_DETERMINISTIC*.txt PHASE1_MANIFEST.txt \
               EXPERT2_FAST_SCREEN_SUMMARY.txt SEED3_CANARY_WORKFLOW.txt \
               SCENE_GRAPHS_RELATION_AWARE_GATE.txt; do
  find "$RUNS" -name "$pattern" -type f 2>/dev/null | while read -r f; do
    rel="${f#$RUNS/}"
    dest="$EXP/summaries/$rel"
    mkdir -p "$(dirname "$dest")"
    cp "$f" "$dest"
  done
done
# hard-case id 列表
for f in scene_graphs_hard_case_ids.txt scene_graphs_hard_case_dev_ids_64.txt \
         scene_graphs_hard_case_train_ids_full.txt; do
  [ -f "$RUNS/$f" ] && cp "$RUNS/$f" "$EXP/summaries/"
done

echo "==> [3/4] 生成实验 manifest"
MANIFEST="$EXP/manifests/experiment_index.yaml"
cat > "$MANIFEST" << 'HEADER'
# 自动生成 — 实验目录索引
# 运行 prepare_github_upload.sh 更新
experiments:
HEADER

find "$RUNS" -maxdepth 1 -mindepth 1 -type d | sort | while read -r dir; do
  name="$(basename "$dir")"
  size="$(du -sh "$dir" 2>/dev/null | cut -f1)"
  csv_count="$(find "$dir" -name '*.csv' 2>/dev/null | wc -l)"
  pth_count="$(find "$dir" -name '*.pth' 2>/dev/null | wc -l)"
  summary="$(find "$dir" -maxdepth 2 -name '*.txt' ! -name '*.log' 2>/dev/null | head -1)"
  echo "  - name: $name" >> "$MANIFEST"
  echo "    local_size: $size" >> "$MANIFEST"
  echo "    csv_files: $csv_count" >> "$MANIFEST"
  echo "    checkpoints: $pth_count" >> "$MANIFEST"
  if [ -n "$summary" ]; then
    echo "    summary: ${summary#$RUNS/}" >> "$MANIFEST"
  fi
done

# E2E 脚本命令 manifest
cat > "$EXP/manifests/scene_graphs_e2e_commands.sh" << 'EOF'
#!/usr/bin/env bash
# Scene Graphs 双臂 E2E — 摘自 scripts/run_scene_graphs_e2e_two_arm.sh
OUT_ROOT="${OUT_ROOT:-../experiments/runs/scene_graphs_e2e}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd MixRAG-main
bash scripts/run_scene_graphs_e2e_two_arm.sh
EOF
chmod +x "$EXP/manifests/scene_graphs_e2e_commands.sh"

# external_data 模板
if [ ! -f "$EXP/manifests/external_data.yaml" ]; then
  cat > "$EXP/manifests/external_data.yaml" << 'EOF'
# 填写大文件外部下载链接（见 DATA_MANIFEST.md）
llama_2_7b_hf:
  source: https://huggingface.co/meta-llama/Llama-2-7b-hf
  local_path: MixRAG-main/src/model/Llama-2-7b-hf

scene_graphs_preprocessed:
  source: "<填写 AutoDL 数据集或网盘链接>"
  local_path: MixRAG-main/dataset/scene_graphs/

experiment_checkpoints:
  source: "<可选：checkpoint 打包链接>"
  local_path: MixRAG-experiment-runs/
EOF
fi

echo "==> [4/4] 复制 split 索引到 experiments/manifests/splits"
SPLITS="$EXP/manifests/splits"
mkdir -p "$SPLITS"
for d in "$ROOT/MixRAG-main/dataset/scene_graphs"/split*; do
  [ -d "$d" ] && cp -r "$d" "$SPLITS/$(basename "$d")"
done

echo ""
echo "完成。experiments/ 目录内容:"
du -sh "$EXP"/* 2>/dev/null
echo ""
echo "下一步:"
echo "  1. 编辑 experiments/manifests/external_data.yaml 填写大文件链接"
echo "  2. git add . && git status  # 确认无大文件"
echo "  3. git push origin main"
