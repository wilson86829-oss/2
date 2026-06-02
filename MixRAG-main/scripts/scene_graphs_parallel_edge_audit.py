#!/usr/bin/env python3
"""
Diagnose parallel (src,dst) edges in scene_graphs PCST subgraphs and relation diversity.
Read-only; no training. Run from repo root: python scripts/scene_graphs_parallel_edge_audit.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch

CACHED = os.path.join(_REPO, "dataset/scene_graphs/cached_graphs")
REL_HE = os.path.join(_REPO, "dataset/scene_graphs/hyperedges_rel")
SPLIT_TRAIN = os.path.join(_REPO, "dataset/scene_graphs/split/train_indices.txt")


def load_train_indices():
    with open(SPLIT_TRAIN, "r") as f:
        return [int(x.strip()) for x in f if x.strip()]


def normalize_rel(s) -> str:
    if s is None:
        return ""
    return str(s).strip().lower()


def analyze_sample(index: int):
    """Returns dict with flags and detail, or None if skip (missing files)."""
    gpath = os.path.join(CACHED, f"{index}.pt")
    jpath = os.path.join(REL_HE, f"{index}.json")
    if not os.path.isfile(gpath) or not os.path.isfile(jpath):
        return None
    g = torch.load(gpath, weights_only=False)
    ei = g.edge_index
    if ei is None or ei.numel() == 0:
        return {
            "index": index,
            "num_edges": 0,
            "has_parallel_pair": False,
            "has_parallel_diff_rel": False,
            "parallel_pairs": [],
        }
    with open(jpath, "r", encoding="utf-8") as f:
        payload = json.load(f)
    records = []
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        records = payload[0].get("edge_records") or []
    num_e = ei.shape[1]
    if len(records) != num_e:
        return {
            "index": index,
            "num_edges": num_e,
            "has_parallel_pair": False,
            "has_parallel_diff_rel": False,
            "parallel_pairs": [],
            "note": "rel_json_len_mismatch",
        }
    pairs = []
    rels = []
    for j in range(num_e):
        pairs.append((int(ei[0, j].item()), int(ei[1, j].item())))
        r = records[j].get("edge_attr", "") if isinstance(records[j], dict) else ""
        rels.append(normalize_rel(r))
    pos_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for j, p in enumerate(pairs):
        pos_by_pair[p].append(j)
    parallel = {p: js for p, js in pos_by_pair.items() if len(js) > 1}
    has_parallel = len(parallel) > 0
    has_diff_rel = False
    detail = []
    for p, js in sorted(parallel.items()):
        rset = {rels[j] for j in js}
        diff = len(rset) > 1
        if diff:
            has_diff_rel = True
        detail.append(
            {
                "pair": list(p),
                "count": len(js),
                "relations": sorted(rset),
                "different_relations": diff,
            }
        )
    return {
        "index": index,
        "num_edges": num_e,
        "has_parallel_pair": has_parallel,
        "has_parallel_diff_rel": has_diff_rel,
        "parallel_pairs": detail,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample_size", type=int, default=8000, help="train indices to inspect")
    p.add_argument("--hard_list_out", type=str, default="", help="write one sample id per line")
    args = p.parse_args()

    train = load_train_indices()
    rng = random.Random(args.seed)
    if args.sample_size >= len(train):
        chosen = list(train)
    else:
        chosen = rng.sample(train, args.sample_size)

    n_ok = 0
    n_parallel = 0
    n_diff_rel = 0
    hard_ids: list[int] = []
    examples_parallel_only: list[int] = []
    mismatch_note = 0

    for idx in chosen:
        r = analyze_sample(idx)
        if r is None:
            continue
        n_ok += 1
        if r.get("note") == "rel_json_len_mismatch":
            mismatch_note += 1
            continue
        if r["has_parallel_pair"]:
            n_parallel += 1
            if len(examples_parallel_only) < 5 and not r["has_parallel_diff_rel"]:
                examples_parallel_only.append(idx)
        if r["has_parallel_diff_rel"]:
            n_diff_rel += 1
            hard_ids.append(idx)

    pct = lambda a, b: 100.0 * a / b if b else 0.0
    print("=== scene_graphs parallel-edge audit ===")
    print(f"sample_size_requested: {args.sample_size}")
    print(f"train_split_size: {len(train)}")
    print(f"indices_inspected_ok: {n_ok} (rel_json_len_mismatch: {mismatch_note})")
    print(f"samples_with_parallel_(src,dst): {n_parallel} ({pct(n_parallel, n_ok):.4f}%)")
    print(
        f"samples_with_parallel_AND_different_relations: {n_diff_rel} ({pct(n_diff_rel, n_ok):.4f}%)"
    )
    if examples_parallel_only:
        print(f"example_parallel_same_rel_only_ids (up to 5): {examples_parallel_only}")
    if hard_ids[:10]:
        print(f"example_hard_ids (first 10): {hard_ids[:10]}")

    if args.hard_list_out and hard_ids:
        os.makedirs(os.path.dirname(args.hard_list_out) or ".", exist_ok=True)
        with open(args.hard_list_out, "w") as f:
            for i in hard_ids:
                f.write(f"{i}\n")
        print(f"wrote {len(hard_ids)} ids -> {args.hard_list_out}")


if __name__ == "__main__":
    main()
