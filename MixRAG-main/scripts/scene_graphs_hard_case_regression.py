#!/usr/bin/env python3
"""
Lightweight expert2 regression on a fixed scene_graphs index list (hard-case dev set).
Compares hyperedge_match_mode values (e.g. topology vs relation_aware) without training.

Run from repo root:
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  python scripts/scene_graphs_hard_case_regression.py \\
    --id_file /path/to/scene_graphs_hard_case_dev_ids_64.txt \\
    --batch_size 8 --seed 0 \\
    --output_json /path/to/hard_case_regression.json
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
from torch.utils.data import DataLoader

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
    p.add_argument("--id_file", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_json", type=str, default="")
    p.add_argument("--modes", type=str, default="topology,relation_aware", help="comma-separated")
    p.add_argument(
        "--expert2_fallback_d_ref",
        type=float,
        default=8.0,
        help="e2_low_align_fallback + relation_aware disambiguation trust scale (default 8).",
    )
    cli = p.parse_args()

    with open(cli.id_file) as f:
        ids = [int(x.strip()) for x in f if x.strip()]
    if not ids:
        raise SystemExit("empty id file")

    seed_everything(cli.seed)
    base = _default_train_args()
    base.dataset = "scene_graphs"
    base.batch_size = cli.batch_size
    base.hypermixrag_preset = "paper_track"
    base.expert2_repair_mode = "e2_low_align_fallback"
    base.expert2_fallback_max_beta = 0.38
    base.expert2_fallback_h_ref = 12.0
    base.expert2_fallback_m_ref = 12.0
    base.expert2_fallback_d_ref = float(cli.expert2_fallback_d_ref)
    base.gnn_k = 2
    base.llm_model_path = llama_model_path[base.llm_model_name]

    ds = load_dataset["scene_graphs"]()
    subset = [ds[i] for i in ids]
    loader = DataLoader(
        subset,
        batch_size=cli.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    base.llm_model_path = llama_model_path[base.llm_model_name]
    model = load_model[base.model_name](graph_type=ds.graph_type, args=base, init_prompt=ds.prompt)
    model.eval()
    expert2 = model.graph_encoder.expert2

    modes = [m.strip() for m in cli.modes.split(",") if m.strip()]
    report = {
        "id_file": os.path.abspath(cli.id_file),
        "num_samples": len(ids),
        "batch_size": cli.batch_size,
        "num_batches": len(loader),
        "seed": cli.seed,
        "expert2_fallback_d_ref": float(cli.expert2_fallback_d_ref),
        "modes": {},
    }

    for mode in modes:
        expert2.hyperedge_match_mode = mode
        batch_hooks: list[dict] = []
        losses: list[float] = []

        def _hook(_m, _inp, out):
            _tensor, edge_mask = out
            batch_hooks.append(
                {
                    "hyperedge_alignment_hits": int(getattr(expert2, "_last_hyperedge_alignment_hits", 0)),
                    "edge_mask_sum": float(edge_mask.detach().sum().item()) if edge_mask is not None else 0.0,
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
                for batch in loader:
                    loss = model(batch)
                    losses.append(float(loss.item()))
        finally:
            h.remove()

        agg = {
            "hyperedge_alignment_hits_sum": sum(x["hyperedge_alignment_hits"] for x in batch_hooks),
            "hyperedge_relation_disambiguations_sum": sum(
                x["hyperedge_relation_disambiguations"] for x in batch_hooks
            ),
            "hyperedge_relation_attr_uses_sum": sum(x["hyperedge_relation_attr_uses"] for x in batch_hooks),
            "edge_mask_sum_sum": sum(x["edge_mask_sum"] for x in batch_hooks),
            "expert2_out_norm_sum": sum(x["expert2_out_norm"] for x in batch_hooks),
            "loss_mean": sum(losses) / max(len(losses), 1),
            "loss_per_batch": losses,
            "per_batch_hooks": batch_hooks,
        }
        report["modes"][mode] = agg

    print(json.dumps({k: v for k, v in report.items() if k != "modes"}, indent=2))
    print(json.dumps(report["modes"], indent=2))
    if cli.output_json:
        os.makedirs(os.path.dirname(cli.output_json) or ".", exist_ok=True)
        with open(cli.output_json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
