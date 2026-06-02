#!/usr/bin/env python3
"""
Single LLM load: same hard-case batch, expert2 topology vs relation_aware hook stats.
Run from repo root. No training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch

from src.config import parse_args_llama  # noqa: E402
from src.dataset import load_dataset  # noqa: E402
from src.model import load_model, llama_model_path  # noqa: E402
from src.utils.collate import collate_fn  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402


def _default_train_args():
    argv_bak = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        return parse_args_llama()
    finally:
        sys.argv = argv_bak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hard_id_file", type=str, required=True)
    p.add_argument("--num_samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_json", type=str, default="")
    args_ns = p.parse_args()

    with open(args_ns.hard_id_file) as f:
        ids = [int(x.strip()) for x in f if x.strip()][: args_ns.num_samples]

    seed_everything(args_ns.seed)
    base = _default_train_args()
    base.dataset = "scene_graphs"
    base.batch_size = min(len(ids), 8)
    base.hypermixrag_preset = "paper_track"
    base.expert2_repair_mode = "e2_low_align_fallback"
    base.expert2_fallback_max_beta = 0.38
    base.expert2_fallback_h_ref = 12.0
    base.expert2_fallback_m_ref = 12.0
    base.gnn_k = 2
    base.llm_model_path = llama_model_path[base.llm_model_name]

    ds = load_dataset["scene_graphs"]()
    rows = [ds[i] for i in ids]
    if not rows:
        print("no samples")
        return
    batch = collate_fn(rows)

    base.llm_model_path = llama_model_path[base.llm_model_name]
    model = load_model[base.model_name](graph_type=ds.graph_type, args=base, init_prompt=ds.prompt)
    model.eval()
    expert2 = model.graph_encoder.expert2

    results = {"sample_ids": ids, "modes": {}}

    for mode in ("topology", "relation_aware"):
        expert2.hyperedge_match_mode = mode
        hook_out: list[dict] = []

        def _hook(_m, _inp, out):
            _tensor, edge_mask = out
            hook_out.append(
                {
                    "hyperedge_alignment_hits": int(getattr(expert2, "_last_hyperedge_alignment_hits", 0)),
                    "edge_mask_sum": float(edge_mask.detach().sum().item()) if edge_mask is not None else None,
                    "hyperedge_relation_attr_uses": int(getattr(expert2, "_last_hyperedge_relation_attr_uses", 0)),
                    "hyperedge_relation_disambiguations": int(
                        getattr(expert2, "_last_hyperedge_relation_disambiguations", 0)
                    ),
                    "expert2_out_norm": float(_tensor.detach().float().norm().item()),
                }
            )

        h = expert2.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                loss = model(batch)
            results["modes"][mode] = {
                "loss": float(loss.item()),
                "hook": hook_out[0] if hook_out else {},
            }
        finally:
            h.remove()

    print(json.dumps(results, indent=2))
    if args_ns.output_json:
        os.makedirs(os.path.dirname(args_ns.output_json) or ".", exist_ok=True)
        with open(args_ns.output_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
