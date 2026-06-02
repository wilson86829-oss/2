# 实验复现指南

本文档说明如何从零复现 MixRAG / Hyper-MixRAG 实验。Git 仓库只包含**代码 + 实验元数据 + 评估结果**；大模型权重与预处理数据需额外准备（见 [DATA_MANIFEST.md](DATA_MANIFEST.md)）。

## 1. 环境

```bash
conda create --name MixRAG python=3.9 -y
conda activate MixRAG

conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.0.1+cu118.html
pip install -r requirements.txt
```

已知兼容性问题（见 `MixRAG-main/README_local_progress.md`）：
- `peft==0.17.1` 与 `transformers==4.37.2` 可能冲突；若导入 LLM 报错，尝试 `peft==0.10.0`。

## 2. 模型权重

1. 在 [HuggingFace Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) 申请访问
2. 下载到 `MixRAG-main/src/model/Llama-2-7b-hf/`
3. 在 `src/model/__init__.py` 中确认本地路径

Sentence-BERT（all-roberta-large-v1）同样需离线放到 `src/model/all-roberta-large-v1/`。

## 3. 数据准备

### ExplaGraphs（~201 MB，已在 Git 中）

```bash
cd MixRAG-main
python -m src.dataset.preprocess.expla_graphs
python -m src.dataset.expla_graphs
```

### Scene Graphs（~26 GB 预处理产物）

**方式 A — 从外部存储恢复**（推荐，见 `experiments/manifests/external_data.yaml`）

**方式 B — 本地重新预处理**

```bash
python -m src.dataset.preprocess.scene_graphs
python -m src.dataset.scene_graphs
```

官方实验 split 索引已在 Git 中：
`dataset/scene_graphs/split_official_train4096_val1024_rng0/`

### WebQSP

```bash
python -m src.dataset.preprocess.webqsp
python -m src.dataset.webqsp
```

## 4. 核心实验命令

### 4.1 Scene Graphs 双臂 E2E（baseline vs Hyper-MixRAG）

```bash
cd MixRAG-main
OUT_ROOT=../experiments/runs/scene_graphs_e2e bash scripts/run_scene_graphs_e2e_two_arm.sh
```

输出：`${OUT_ROOT}/scene_graphs/*.csv` 与 `train_*.log`

### 4.2 论文主表（多 seed）

```bash
cd MixRAG-main
bash run.sh   # seeds 0–3，三数据集 × 多种 model_name
```

### 4.3 Mini split 快速冒烟

```bash
cd MixRAG-main
python train.py --dataset scene_graphs \
  --model_name graph_llm --llm_model_name 7b --llm_frozen True \
  --hypermixrag_preset paper_track --seed 0 \
  --output_dir ../experiments/runs/scene_graphs_mini
```

完整命令与超参见 `experiments/manifests/` 下各实验的 manifest 文件。

## 5. 验证复现结果

1. 训练结束后查看 CSV：`experiments/results/` 下已有历史结果可对比
2. 关键指标：`Test Acc`（grep 日志或读 CSV 最后一行）
3. 运行校验脚本（可选）：

```bash
bash scripts/verify_reproduction.sh
```

## 6. 输出目录约定

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OUT_ROOT` | `MixRAG-experiment-runs/...` | 训练 CSV + checkpoint |
| `--output_dir` | 同上 | train.py 参数 |

建议新实验统一输出到 `experiments/runs/`，与 Git 中归档的 `experiments/results/` 区分。

## 7. 磁盘与 GPU 预估

- Scene Graphs 全量 E2E：~4–5 h/epoch，默认 10 epoch + patience 2 → 每 seed 每 arm 数十 GPU 小时
- Mini split：数小时内可完成，适合验证环境
- checkpoint 单个约数百 MB；训练完可删 checkpoint，仅保留 CSV（见 `README_E2E.txt`）
