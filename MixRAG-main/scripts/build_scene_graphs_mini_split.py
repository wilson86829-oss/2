#!/usr/bin/env python3
"""
Build hard-case-enriched mini train/val/test index lists for scene_graphs (Scheme B).
Does not overwrite official split/. Writes split_mini/ under dataset/scene_graphs.

Selection rule (deterministic, seed=0 for filler shuffle):
  1) Classify each index in the official split as HARD if the PCST subgraph has
     at least one repeated (src,dst) with >=2 distinct relation strings
     (same logic as scene_graphs_parallel_edge_audit / hyperedges_rel alignment).
  2) HARD_FIRST: take all hard indices in sorted order, up to cap.
  3) If |selected| < cap: append shuffled non-hard indices (seed=0) until cap.
  4) If |hard| > cap: selected = hard[:cap] (sorted hard list).

Run from repo root:
  python scripts/build_scene_graphs_mini_split.py
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch

DS = os.path.join(_REPO, "dataset/scene_graphs")
CACHED = os.path.join(DS, "cached_graphs")
REL_HE = os.path.join(DS, "hyperedges_rel")
SPLIT_DIR = os.path.join(DS, "split")
OUT_DIR = os.path.join(DS, "split_mini")

CAP_TRAIN = 1024
CAP_VAL = 256
CAP_TEST = 256
FILLER_SEED = 0


def _norm(s):
    if s is None:
        return ""
    return str(s).strip().lower()


def is_hard_case(index: int) -> bool:
    gpath = os.path.join(CACHED, f"{index}.pt")
    jpath = os.path.join(REL_HE, f"{index}.json")
    if not os.path.isfile(gpath) or not os.path.isfile(jpath):
        return False
    g = torch.load(gpath, weights_only=False)
    ei = g.edge_index
    if ei is None or ei.numel() == 0:
        return False
    with open(jpath, "r", encoding="utf-8") as f:
        payload = json.load(f)
    recs = []
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        recs = payload[0].get("edge_records") or []
    if len(recs) != ei.shape[1]:
        return False
    pos = defaultdict(list)
    for j in range(ei.shape[1]):
        p = (int(ei[0, j].item()), int(ei[1, j].item()))
        pos[p].append(j)
    for js in pos.values():
        if len(js) <= 1:
            continue
        rset = {_norm(recs[j].get("edge_attr")) for j in js}
        if len(rset) > 1:
            return True
    return False


def load_split(name: str) -> list[int]:
    with open(os.path.join(SPLIT_DIR, f"{name}_indices.txt")) as f:
        return [int(x.strip()) for x in f if x.strip()]


def build_mini(pool: list[int], cap: int, rng: random.Random) -> tuple[list[int], int]:
    """Returns (indices, n_hard_in_result)."""
    hard = sorted(i for i in pool if is_hard_case(i))
    if len(hard) >= cap:
        chosen = hard[:cap]
        return chosen, len(chosen)
    chosen = list(hard)
    non_hard = sorted(i for i in pool if i not in chosen)
    rng.shuffle(non_hard)
    need = cap - len(chosen)
    chosen.extend(non_hard[:need])
    return chosen, len(hard)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(FILLER_SEED)

    train_p = load_split("train")
    val_p = load_split("val")
    test_p = load_split("test")

    train_m, nh_tr = build_mini(train_p, CAP_TRAIN, rng)
    val_m, nh_va = build_mini(val_p, CAP_VAL, rng)
    test_m, nh_te = build_mini(test_p, CAP_TEST, rng)

    # n_hard in result: if truncated, count how many of chosen are hard
    def count_hard(chosen: list[int]) -> int:
        return sum(1 for i in chosen if is_hard_case(i))

    # nh_tr from build_mini is wrong when len(hard)>=cap - fix count
    nh_tr = count_hard(train_m)
    nh_va = count_hard(val_m)
    nh_te = count_hard(test_m)

    for name, rows in (
        ("train", train_m),
        ("val", val_m),
        ("test", test_m),
    ):
        p = os.path.join(OUT_DIR, f"{name}_indices.txt")
        with open(p, "w") as f:
            for i in rows:
                f.write(f"{i}\n")

    meta = {
        "out_dir": OUT_DIR,
        "cap_train": CAP_TRAIN,
        "cap_val": CAP_VAL,
        "cap_test": CAP_TEST,
        "filler_seed": FILLER_SEED,
        "n_hard_in_train_mini": nh_tr,
        "n_hard_in_val_mini": nh_va,
        "n_hard_in_test_mini": nh_te,
        "sizes": {"train": len(train_m), "val": len(val_m), "test": len(test_m)},
    }
    with open(os.path.join(OUT_DIR, "mini_split_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
