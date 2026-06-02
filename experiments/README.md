# 实验归档目录

由 `scripts/prepare_github_upload.sh` 从 `MixRAG-experiment-runs/` 自动收集。

| 子目录 | 内容 |
|--------|------|
| `manifests/` | 实验索引、运行命令、split 副本、external_data.yaml |
| `results/` | 各实验评估 CSV（不含 checkpoint） |
| `summaries/` | TUNE_SUMMARY、确定性表格、README 等文本摘要 |

**不包含**：`.pth` checkpoint、完整 `.log`、体积 >100MB 的预处理缓存。

首次 clone 后请运行：

```bash
bash scripts/prepare_github_upload.sh
```

若本地已有 `MixRAG-experiment-runs/`，脚本会同步最新 CSV 与摘要到此目录。
