# MixRAG 实验仓库

基于 [MixRAG](MixRAG-main/README.md) 的 Hyper-MixRAG 扩展与完整实验记录。本仓库设计目标：

1. **保留实验数据** — 评估 CSV、split 索引、实验摘要、命令 manifest
2. **可复现实验** — 源代码 + 脚本 + 复现文档，大文件通过外部存储补充

## 仓库结构

```
.
├── README.md                 ← 本文件
├── REPRODUCTION.md           ← 从零复现实验步骤
├── DATA_MANIFEST.md          ← 数据分层与外部存储说明
├── requirements.txt
├── .gitignore
│
├── MixRAG-main/              ← 源代码（训练/推理/预处理）
│   ├── src/
│   ├── scripts/
│   ├── train.py
│   └── dataset/              ← split 索引 + expla_graphs 原始数据
│
├── experiments/              ← 实验归档（Git 友好）
│   ├── manifests/            ← 各实验命令、配置、external_data.yaml
│   ├── results/              ← 评估 CSV
│   └── summaries/            ← TUNE_SUMMARY、确定性表格等
│
└── scripts/
    ├── prepare_github_upload.sh   ← 收集可上传文件
    └── verify_reproduction.sh     ← 校验环境与关键文件
```

## 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/wilson86829-oss/2.git
cd 2

# 2. 准备实验归档目录（若 clone 后 experiments/ 为空则运行）
bash scripts/prepare_github_upload.sh

# 3. 按 REPRODUCTION.md 配置环境、下载模型、准备数据
conda activate MixRAG
pip install -r requirements.txt

# 4. 运行实验
cd MixRAG-main
bash scripts/run_scene_graphs_e2e_two_arm.sh
```

## 什么进 Git、什么不进

| 进 Git | 不进 Git（外部存储 / 本地生成） |
|--------|--------------------------------|
| 全部 Python 源码 | Llama-2 权重 (~16 GB) |
| 实验 split 索引 | scene_graphs 预处理缓存 (~26 GB) |
| 评估 CSV + 摘要 txt | 训练 checkpoint (.pth) |
| 运行脚本与 manifest | 完整 .log 文件 |
| expla_graphs 边表 (~201 MB) | archive / recovered 备份 |

详见 [DATA_MANIFEST.md](DATA_MANIFEST.md)。

## 上传到 GitHub

```bash
# 收集 experiments/ 归档
bash scripts/prepare_github_upload.sh

# 初始化并推送（首次）
git init
git add .
git status          # 确认无大文件误加入
git commit -m "Initial: MixRAG code + experiment manifests and results"
git remote add origin https://github.com/wilson86829-oss/2.git
git branch -M main
git push -u origin main
```

推送前务必检查 `git status`，确保无 `.pth` / `cached_graphs` / 模型权重被加入。

### 重要：`MixRAG-main` 含独立 Git 历史

当前 `MixRAG-main/.git` 会导致根仓库无法追踪其源码。推送 monorepo 前需：

```bash
rm -rf MixRAG-main/.git
git add MixRAG-main/
```

若需保留原 commit 历史，可改用 `git subtree` 或把 MixRAG-main 作为子模块。

## 引用

MixRAG 原始论文与代码请参考 `MixRAG-main/README.md` 与 `LICENSE`。
