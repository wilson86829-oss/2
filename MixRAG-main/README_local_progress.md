# MixRAG 当前进展记录

## 已完成
- 将 sentence-transformers/all-roberta-large-v1 改为本地离线路径
- 成功在 AutoDL 上离线加载本地 SBERT
- SceneGraphs 预处理已跑通
- SceneGraphs dataset / dataloader smoke test 已通过
- ExplaGraphs 预处理已跑通
- ExplaGraphs dataset / dataloader smoke test 已通过
- 图编码半链 smoke test 已通过：
  dataset -> collate -> gnn(graph, q_embs) -> graph embeds

## 当前已知问题
- 完整 GraphLLM forward 仍受 LLM 权重缺失限制
- peft==0.17.1 与 transformers==4.37.2 不兼容，导入 llm 时会报 EncoderDecoderCache 错误
- WebQSP 尚未离线准备完成

## 当前目标
- 开始 Hyper-MixRAG 第一刀
- 优先改 src/model/gnn.py
- 保持 q_embs 接口不变
- 先不动训练外壳和 eval

## 数据流主链
原始数据
-> preprocess
-> graphs / q_embs / cached_graphs / cached_desc
-> dataset.__getitem__()
-> collate_fn
-> graph_llm.encode_graphs()
-> gnn
-> graph embeddings
