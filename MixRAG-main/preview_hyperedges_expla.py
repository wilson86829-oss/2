import json
import os

import pandas as pd
import torch

from src.dataset.expla_graphs import ExplaGraphsDataset, PATH
from src.dataset.preprocess.hypergraph_builder import HypergraphBuilder


def _summarize_nodes_edges(sample_id: int):
    nodes_path = f"{PATH}/nodes/{sample_id}.csv"
    edges_path = f"{PATH}/edges/{sample_id}.csv"
    nodes = pd.read_csv(nodes_path)
    edges = pd.read_csv(edges_path)
    return nodes, edges


def _ensure_hyper(sample_id: int, item: dict):
    if "hyperedges" in item and "incidence" in item and item["hyperedges"] is not None:
        return item["hyperedges"], item.get("hyperedge_text"), item.get("node2hyperedge"), item["incidence"]

    builder = HypergraphBuilder(top_k=5)
    # Derive arg1/arg2 from the dataset's question text.
    q = item.get("question", "")
    a1 = ""
    a2 = ""
    if isinstance(q, str):
        if "Argument 1:" in q and "Argument 2:" in q:
            try:
                a1 = q.split("Argument 1:", 1)[1].split("Argument 2:", 1)[0].strip()
                a2 = q.split("Argument 2:", 1)[1].split("\n", 1)[0].strip()
            except Exception:
                a1, a2 = "", ""

    payload = builder.build_from_csv(
        f"{PATH}/nodes/{sample_id}.csv",
        f"{PATH}/edges/{sample_id}.csv",
        arg1=a1,
        arg2=a2,
        question=q,
    )
    return payload.hyperedges, payload.hyperedge_text, payload.node2hyperedge, payload.incidence


def main():
    dataset = ExplaGraphsDataset()
    sample_ids = [0, 1, 2]

    for sid in sample_ids:
        item = dataset[sid]
        nodes, edges = _summarize_nodes_edges(sid)
        hyperedges, hyperedge_text, node2hyperedge, incidence = _ensure_hyper(sid, item)

        # Extract arg1/arg2 for printing
        q = item.get("question", "")
        a1 = ""
        a2 = ""
        if isinstance(q, str) and "Argument 1:" in q and "Argument 2:" in q:
            try:
                a1 = q.split("Argument 1:", 1)[1].split("Argument 2:", 1)[0].strip()
                a2 = q.split("Argument 2:", 1)[1].split("\n", 1)[0].strip()
            except Exception:
                a1, a2 = "", ""

        print("=" * 80)
        print(f"sample id: {sid}")
        print(f"question:\n{item['question']}")
        if a1 or a2:
            print(f"arg1: {a1}")
            print(f"arg2: {a2}")
        print(f"label: {item['label']}")
        print(f"nodes: {len(nodes)} | edges: {len(edges)}")
        if len(nodes) > 0:
            print("node_attr preview:", nodes["node_attr"].head(5).tolist())
        if len(edges) > 0:
            print("edge_attr preview:", edges["edge_attr"].head(5).tolist())

        print(f"num hyperedges: {len(hyperedges)}")
        print("hyperedges (first 10):")
        for he in hyperedges[:10]:
            score = he.get("score", None)
            anchor = he.get("anchor", None)
            has_bridge = he.get("has_bridge", None)
            print(f"- hyperedge_id={he.get('hyperedge_id')} score={score} anchor={anchor} has_bridge={has_bridge}")
            print(f"  text: {he.get('text')}")

        print("hyperedge_text (first 10):")
        if isinstance(hyperedge_text, dict):
            for k in sorted(list(hyperedge_text.keys()))[:10]:
                print(f"{k}: {hyperedge_text[k]}")
        else:
            print(hyperedge_text)

        if torch.is_tensor(incidence):
            print(f"incidence shape: {tuple(incidence.shape)} dtype={incidence.dtype}")
        else:
            print("incidence: <not a tensor>")


if __name__ == "__main__":
    main()

