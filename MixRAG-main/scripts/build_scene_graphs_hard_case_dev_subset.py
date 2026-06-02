#!/usr/bin/env python3
"""
Build a fixed small dev subset from scene_graphs_hard_case_train_ids_full.txt
by ranking hard cases on parallel-edge ambiguity strength (reproducible).

Run from repo root:
  python scripts/build_scene_graphs_hard_case_dev_subset.py \\
    --full_id_file /path/to/scene_graphs_hard_case_train_ids_full.txt \\
    --out_file /path/to/scene_graphs_hard_case_dev_ids_64.txt \\
    --subset_size 64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch


def _norm(s):
    if s is None:
        return ""
    return str(s).strip().lower()


def score_hard_case(index: int, cached_root: str, rel_root: str) -> tuple[int, int, int] | None:
    """
    Returns (n_diff_groups, n_parallel_edges, num_edges) or None if skip.
    n_diff_groups: count of (src,dst) with multiplicity>1 and >=2 distinct relations.
    n_parallel_edges: total edges participating in those groups.
    """
    gpath = os.path.join(cached_root, f"{index}.pt")
    jpath = os.path.join(rel_root, f"{index}.json")
    if not os.path.isfile(gpath) or not os.path.isfile(jpath):
        return None
    g = torch.load(gpath, weights_only=False)
    ei = g.edge_index
    if ei is None or ei.numel() == 0:
        return (0, 0, 0)
    with open(jpath, "r", encoding="utf-8") as f:
        payload = json.load(f)
    recs = []
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        recs = payload[0].get("edge_records") or []
    num_e = ei.shape[1]
    if len(recs) != num_e:
        return None
    pos = defaultdict(list)
    for j in range(num_e):
        p = (int(ei[0, j].item()), int(ei[1, j].item()))
        pos[p].append(j)
    n_diff_groups = 0
    n_parallel_edges = 0
    for js in pos.values():
        if len(js) <= 1:
            continue
        rset = {_norm(recs[j].get("edge_attr")) for j in js}
        if len(rset) > 1:
            n_diff_groups += 1
            n_parallel_edges += len(js)
    return (n_diff_groups, n_parallel_edges, num_e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full_id_file", type=str, required=True)
    p.add_argument("--out_file", type=str, required=True)
    p.add_argument("--subset_size", type=int, default=64)
    p.add_argument(
        "--cached_graphs",
        type=str,
        default="",
        help="default: <repo>/dataset/scene_graphs/cached_graphs",
    )
    p.add_argument(
        "--hyperedges_rel",
        type=str,
        default="",
        help="default: <repo>/dataset/scene_graphs/hyperedges_rel",
    )
    args = p.parse_args()

    cached = args.cached_graphs or os.path.join(_REPO, "dataset/scene_graphs/cached_graphs")
    relh = args.hyperedges_rel or os.path.join(_REPO, "dataset/scene_graphs/hyperedges_rel")

    with open(args.full_id_file) as f:
        all_ids = [int(x.strip()) for x in f if x.strip()]

    scored = []
    for idx in all_ids:
        sc = score_hard_case(idx, cached, relh)
        if sc is None:
            continue
        n_diff, n_par_e, num_e = sc
        scored.append((idx, n_diff, n_par_e, num_e))

    # Prefer more distinct ambiguous groups, then more parallel edges, then stable id order
    scored.sort(key=lambda t: (-t[1], -t[2], t[0]))
    chosen = [t[0] for t in scored[: args.subset_size]]

    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
    with open(args.out_file, "w") as f:
        for i in chosen:
            f.write(f"{i}\n")

    print(f"total_ids_in_full_file: {len(all_ids)}")
    print(f"scored_ok: {len(scored)}")
    print(f"subset_size: {len(chosen)}")
    print(f"written: {args.out_file}")
    print("selection_rule: sort by (-n_diff_relation_parallel_groups, -n_edges_in_those_groups, index)")
    if chosen[:5]:
        print(f"first_five_ids: {chosen[:5]}")


if __name__ == "__main__":
    main()
