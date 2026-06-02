# 数据清单（DATA MANIFEST）

本文件记录本地全部实验资产及其在 GitHub / 外部存储中的归属，便于他人复现实验。

## 总体积概览

| 路径 | 体积 | 是否进 Git | 说明 |
|------|------|-----------|------|
| `MixRAG-main/src/model/` | ~16 GB | 否 | Llama-2-7b 等权重，从 HuggingFace 下载 |
| `MixRAG-main/dataset/scene_graphs/` | ~26 GB | 部分 | split 索引进 Git；graphs/cached_* 外部存储 |
| `MixRAG-main/dataset/webqsp/` | ~2.6 GB | 否 | 预处理脚本可重建 |
| `MixRAG-main/dataset/expla_graphs*` | ~201 MB | 是 | 原始边表 CSV，可进 Git 或 Git LFS |
| `MixRAG-experiment-runs/` | ~18 GB | 部分 | CSV + 摘要进 Git；checkpoint 外部存储 |
| `MixRAG-experiment-archive/` | ~3.9 GB | 否 | 历史备份，仅保留 manifest |
| `MixRAG-recovered-data/` | ~6.8 GB | 否 | 恢复用快照，仅保留 manifest |

GitHub 单文件上限 100 MB，仓库建议控制在 1 GB 以内；**约 75 GB 本地数据不可能全部 push**。

---

## Layer 1 — 必须进 Git（代码 + 复现元数据）

```
MixRAG-main/
├── src/                          # 全部源代码
├── scripts/                      # 实验驱动脚本
├── train.py, inference.py, run.sh
├── README.md
├── dataset/
│   ├── scene_graphs/split*/      # train/val/test 索引 (~600 KB)
│   └── expla_graphs/             # 原始边表 (~201 MB)
└── *.txt                         # 工作流/状态说明（SCENE_GRAPHS_*.txt 等）

experiments/
├── manifests/                    # 各实验命令、seed、超参
├── results/                      # 评估 CSV (~92 MB)
└── summaries/                    # TUNE_SUMMARY、DETERMINISM 等文本
```

---

## Layer 2 — 建议 Git LFS 或外部网盘

| 内容 | 本地路径示例 | 建议方式 |
|------|-------------|---------|
| ExplaGraphs 边表（若单文件 >100MB） | `dataset/expla_graphs/edges/` | Git LFS |
| Scene Graphs 预处理产物 | `dataset/scene_graphs/cached_graphs/` | AutoDL 数据集 / 百度网盘 |
| 实验 checkpoint | `MixRAG-experiment-runs/**/checkpoint_best.pth` | 外部存储，manifest 中记录 SHA256 |
| WebQSP 预处理 | `dataset/webqsp/` | 按 README 重新 preprocess |

---

## Layer 3 — 仅本地保留 / 可删除

- `MixRAG-experiment-runs/archive_snapshot/` — 重复备份
- `MixRAG-recovered-data/` — 恢复中间态
- `*.log` — 完整训练日志（Git 中保留 `summaries/` 摘要即可）
- `wandb/` — 离线 wandb 缓存

---

## 外部存储填写区（上传前请补全链接）

在下方填写你实际上传大文件后的下载地址：

```yaml
# external_data.yaml — 复制到 experiments/manifests/external_data.yaml 并填写
llama_2_7b_hf:
  source: https://huggingface.co/meta-llama/Llama-2-7b-hf
  local_path: MixRAG-main/src/model/Llama-2-7b-hf
  note: 需 Meta 授权 + HF token

scene_graphs_preprocessed:
  source: "<填写：AutoDL 数据集 / 网盘链接>"
  local_path: MixRAG-main/dataset/scene_graphs/
  sha256: "<可选>"

experiment_checkpoints:
  source: "<填写：checkpoint 打包下载链接>"
  local_path: MixRAG-experiment-runs/
  note: 仅当需要跳过训练直接 eval 时需要
```

---

## 各实验目录对照

| 实验目录 | 用途 | 保留优先级 |
|---------|------|-----------|
| `scene_graphs_e2e_20260215` | baseline vs hyper 双臂 E2E | 高 — CSV + README_E2E |
| `scene_graphs_official_lbudget_s0/s1` | official split L-budget | 高 |
| `scene_graphs_mini_e2e` | mini split 快速验证 | 中 |
| `explagraphs_bv2_det_seeds12_20260404` | BV2 确定性 seeds 0–3 | 高 |
| `explagraphs_bs5_det_ab12_20260404_160718` | BS5 确定性 AB | 中（体积 7 GB，仅摘要） |
| `explagraphs_e2_repair_rank_20260330` | E2 repair 排序 | 高 — 体积小 |

运行 `bash scripts/prepare_github_upload.sh` 可自动收集 Layer 1 内容到 `experiments/`。
