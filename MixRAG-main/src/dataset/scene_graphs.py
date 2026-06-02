import io
import json
import os
import pandas as pd
import torch
from tqdm import tqdm
from torch.utils.data import Dataset

import sys

# Add the absolute path to the `src` directory
sys.path.append(os.path.abspath("/home/lihuil2/G-Retriever/src/.."))

from src.dataset.utils.retrieval import retrieval_via_pcst


model_name = 'sbert'
path = 'dataset/scene_graphs'
path_nodes = f'{path}/nodes'
path_edges = f'{path}/edges'
path_graphs = f'{path}/graphs'

cached_graph = f'{path}/cached_graphs'
cached_desc = f'{path}/cached_desc'
# Minimal hyperedge cache: one JSON per sample, ExplaGraphs-compatible edge_records only.
hyperedges_min_dir = f'{path}/hyperedges_min'
# Richer cache: edge_records include relation strings from cached_desc (PCST subgraph), same topology as edge_index.
hyperedges_rel_dir = f'{path}/hyperedges_rel'


def edge_index_to_min_hyperedges(edge_index):
    """
    Build the smallest payload expert2 alignment understands:
    a list of dicts, each with edge_records [{src,dst}, ...] in local graph node ids.
    One dict bundles all edges of the cached subgraph (derived from PyG edge_index).
    """
    if edge_index is None or edge_index.numel() == 0:
        return []
    ei = edge_index.long()
    records = []
    for j in range(ei.shape[1]):
        u, v = int(ei[0, j].item()), int(ei[1, j].item())
        records.append({"src": u, "dst": v})
    if not records:
        return []
    return [{"edge_records": records}]


def _split_cached_desc_node_and_edge_csv(desc_text):
    """
    cached_desc is two concatenated CSV blocks (see retrieval_via_pcst):
      nodes: node_id,node_attr
      edges: src,edge_attr,dst  (global graph ids in src/dst)
    Returns (nodes_csv_str, edges_csv_str) or (None, None) if parsing fails.
    """
    if not desc_text or not desc_text.strip():
        return None, None
    lines = desc_text.strip().split("\n")
    edge_header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("src,") and "edge_attr" in line and "dst" in line:
            edge_header_idx = i
            break
    if edge_header_idx is None:
        return None, None
    node_block = "\n".join(lines[:edge_header_idx]).strip()
    edge_block = "\n".join(lines[edge_header_idx:]).strip()
    if not node_block or not edge_block:
        return None, None
    return node_block, edge_block


def _pcst_desc_edge_rows_local(graph, desc_text):
    """
    If cached_desc aligns with graph.edge_index, return ordered rows
    (u_loc, v_loc, rel_str) per edge column; else None (caller falls back to topology-only).
    Empty edge_index returns [] (valid, no rows).
    """
    if graph.edge_index is None or graph.edge_index.numel() == 0:
        return []
    node_block, edge_block = _split_cached_desc_node_and_edge_csv(desc_text)
    if node_block is None:
        return None
    try:
        nodes_df = pd.read_csv(io.StringIO(node_block))
        edges_df = pd.read_csv(io.StringIO(edge_block))
    except Exception:
        return None
    if "node_id" not in nodes_df.columns or not {"src", "dst", "edge_attr"}.issubset(edges_df.columns):
        return None
    g2l = {}
    for pos in range(len(nodes_df)):
        g2l[int(nodes_df.iloc[pos]["node_id"])] = pos
    ei = graph.edge_index.long()
    num_e = ei.shape[1]
    if len(edges_df) != num_e:
        return None
    rows = []
    for j in range(num_e):
        u_loc, v_loc = int(ei[0, j].item()), int(ei[1, j].item())
        row = edges_df.iloc[j]
        try:
            gs, gd = int(row["src"]), int(row["dst"])
        except Exception:
            return None
        if gs not in g2l or gd not in g2l:
            return None
        if g2l[gs] != u_loc or g2l[gd] != v_loc:
            return None
        rel = row["edge_attr"]
        rel_str = "" if rel is None or (isinstance(rel, float) and pd.isna(rel)) else str(rel)
        rows.append((u_loc, v_loc, rel_str))
    return rows


def edge_index_to_rel_hyperedges(graph, desc_text):
    """
    Build one hyperedge bundle with edge_records [{src, dst, edge_attr}, ...] in local ids,
    aligned with graph.edge_index and sourced from cached_desc relation labels.
    Falls back to topology-only minimal records if desc alignment fails.
    """
    rows = _pcst_desc_edge_rows_local(graph, desc_text)
    if rows is None:
        return edge_index_to_min_hyperedges(graph.edge_index)
    if not rows:
        return []
    records = [{"src": u, "dst": v, "edge_attr": r} for u, v, r in rows]
    return [{"edge_records": records, "bundle_role": "pcst_subgraph_rel"}]


class SceneGraphsDataset(Dataset):
    def __init__(self):
        super().__init__()
        self.prompt = None
        self.graph = None
        self.graph_type = 'Scene Graph'
        self.questions = pd.read_csv(f'{path}/questions.csv')
        self.q_embs = torch.load(f'{path}/q_embs.pt', weights_only=False)
        # Optional mini-benchmark: set SCENE_GRAPHS_SPLIT_DIR to e.g. dataset/scene_graphs/split_mini
        _env = os.environ.get("SCENE_GRAPHS_SPLIT_DIR", "").strip()
        self._split_dir = _env if _env else f"{path}/split"

    def _load_or_build_min_hyperedges(self, index, graph):
        os.makedirs(hyperedges_min_dir, exist_ok=True)
        cache_path = f'{hyperedges_min_dir}/{index}.json'
        if os.path.isfile(cache_path):
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        payload = edge_index_to_min_hyperedges(graph.edge_index)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
        return payload

    def _load_or_build_rel_hyperedges(self, index, graph):
        os.makedirs(hyperedges_rel_dir, exist_ok=True)
        cache_path = f'{hyperedges_rel_dir}/{index}.json'
        if os.path.isfile(cache_path):
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        desc_path = f'{cached_desc}/{index}.txt'
        desc_text = ""
        if os.path.isfile(desc_path):
            with open(desc_path, 'r', encoding='utf-8') as f:
                desc_text = f.read()
        payload = edge_index_to_rel_hyperedges(graph, desc_text)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
        return payload

    def __len__(self):
        """Return the len of the dataset."""
        return len(self.questions)

    def __getitem__(self, index):
        data = self.questions.iloc[index]
        question = f'Question: {data["question"]}\n\nAnswer:'
        graph = torch.load(f'{cached_graph}/{index}.pt', weights_only=False)
        desc = open(f'{cached_desc}/{index}.txt', 'r').read()
        q_emb = self.q_embs[index]
        hyperedges = self._load_or_build_rel_hyperedges(index, graph)
        # Parallel relation strings for expert2 relation-aware hyperedge matching (PyG Batch nests list per graph).
        erows = _pcst_desc_edge_rows_local(graph, desc)
        if erows is not None:
            graph.edge_relation = [r[2] for r in erows]

        return {
            'id': index,
            'image_id': data['image_id'],
            'question': question,
            'label': data['answer'],
            'full_label': data['full_answer'],
            'graph': graph,
            'desc': desc,
            'q_embs': q_emb,
            'hyperedges': hyperedges,
        }

    def get_idx_split(self):

        # Load the saved indices (official split/ or SCENE_GRAPHS_SPLIT_DIR override)
        with open(f'{self._split_dir}/train_indices.txt', 'r') as file:
            train_indices = [int(line.strip()) for line in file]
        with open(f'{self._split_dir}/val_indices.txt', 'r') as file:
            val_indices = [int(line.strip()) for line in file]
        with open(f'{self._split_dir}/test_indices.txt', 'r') as file:
            test_indices = [int(line.strip()) for line in file]

        return {'train': train_indices, 'val': val_indices, 'test': test_indices}


def preprocess():
    os.makedirs(cached_desc, exist_ok=True)
    os.makedirs(cached_graph, exist_ok=True)

    questions = pd.read_csv(f'{path}/questions.csv')
    q_embs = torch.load(f'{path}/q_embs.pt', weights_only=False)
    for index in tqdm(range(len(questions))):
        if os.path.exists(f'{cached_graph}/{index}.pt'):
            continue
        image_id = questions.iloc[index]['image_id']
        graph = torch.load(f'{path_graphs}/{image_id}.pt', weights_only=False)
        nodes = pd.read_csv(f'{path_nodes}/{image_id}.csv')
        edges = pd.read_csv(f'{path_edges}/{image_id}.csv')
        subg, desc = retrieval_via_pcst(graph, q_embs[index], nodes, edges, topk=3, topk_e=3, cost_e=0.5)
        torch.save(subg, f'{cached_graph}/{index}.pt')
        open(f'{cached_desc}/{index}.txt', 'w').write(desc)


if __name__ == '__main__':
    preprocess()

    dataset = SceneGraphsDataset()

    data = dataset[0]
    for k, v in data.items():
        print(f'{k}: {v}')

    split_ids = dataset.get_idx_split()
    for k, v in split_ids.items():
        print(f'# {k}: {len(v)}')
