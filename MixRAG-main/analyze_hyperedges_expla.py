import json
import os
from collections import Counter
from statistics import mean


PATH = "dataset/expla_graphs/hypergraph_cache"
OUT_JSON = "hyperedge_audit_expla.json"


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _cache_paths(sample_id):
    return {
        "hyperedges": f"{PATH}/hyperedges/{sample_id}.json",
        "hyperedge_text": f"{PATH}/hyperedge_text/{sample_id}.json",
        "node2hyperedge": f"{PATH}/node2hyperedge/{sample_id}.json",
        "incidence": f"{PATH}/incidence/{sample_id}.pt",
    }


def _all_cache_files_exist(sample_id):
    p = _cache_paths(sample_id)
    return all(os.path.exists(v) for v in p.values())


def _example_record(sample_id, he):
    text = str(he.get("text", ""))
    if len(text) > 180:
        text = text[:180] + "..."
    return {
        "sample_id": sample_id,
        "hyperedge_id": he.get("hyperedge_id"),
        "score": he.get("score"),
        "anchor": he.get("anchor", "missing"),
        "has_bridge": he.get("has_bridge"),
        "text_preview": text,
    }


def main():
    num_samples_checked = 100
    sample_ids = list(range(num_samples_checked))

    num_missing_cache = 0
    num_zero_hyperedges = 0
    counts_present = []
    anchor_counter = Counter()
    bridge_counter = Counter()
    strong_examples = []
    weak_examples = []

    for sid in sample_ids:
        if not _all_cache_files_exist(sid):
            num_missing_cache += 1
            continue

        hyperedges = _read_json(_cache_paths(sid)["hyperedges"])
        n_h = len(hyperedges)
        counts_present.append(n_h)

        if n_h == 0:
            num_zero_hyperedges += 1
            continue

        for he in hyperedges:
            anchor = str(he.get("anchor", "missing"))
            has_bridge = he.get("has_bridge", "missing")
            score = he.get("score", 0.0)
            try:
                score_f = float(score)
            except Exception:
                score_f = 0.0

            anchor_counter[anchor] += 1
            if isinstance(has_bridge, bool):
                bridge_counter[str(has_bridge).lower()] += 1
            else:
                bridge_counter["missing"] += 1

            # Strong bridge-like
            if isinstance(has_bridge, bool) and has_bridge and anchor == "both" and score_f >= 7.0:
                strong_examples.append(_example_record(sid, he))

            # Weak / noisy
            if (anchor in ("neither", "missing")) or ((isinstance(has_bridge, bool) and not has_bridge) and score_f <= 3.0):
                weak_examples.append(_example_record(sid, he))

    if counts_present:
        min_h = min(counts_present)
        max_h = max(counts_present)
        avg_h = float(mean(counts_present))
    else:
        min_h = 0
        max_h = 0
        avg_h = 0.0

    strong_examples = strong_examples[:8]
    weak_examples = weak_examples[:8]

    bridge_total = sum(bridge_counter.values())
    bridge_true = bridge_counter.get("true", 0)
    bridge_true_ratio = float(bridge_true / bridge_total) if bridge_total > 0 else 0.0

    summary = {
        "num_samples_checked": num_samples_checked,
        "num_missing_cache": num_missing_cache,
        "num_zero_hyperedges": num_zero_hyperedges,
        "min_hyperedges": min_h,
        "max_hyperedges": max_h,
        "avg_hyperedges": avg_h,
        "anchor_distribution": dict(anchor_counter),
        "has_bridge_distribution": {
            "counts": dict(bridge_counter),
            "true_ratio": bridge_true_ratio,
        },
        "representative_strong_examples": strong_examples,
        "representative_weak_examples": weak_examples,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== ExplaGraphs Hyperedge Audit (first 100 samples) ===")
    print(f"num_samples_checked: {summary['num_samples_checked']}")
    print(f"num_missing_cache: {summary['num_missing_cache']}")
    print(f"num_zero_hyperedges: {summary['num_zero_hyperedges']}")
    print(
        f"hyperedges_per_sample (present-cache only): "
        f"min={summary['min_hyperedges']} max={summary['max_hyperedges']} avg={summary['avg_hyperedges']:.3f}"
    )
    print(f"anchor_distribution: {summary['anchor_distribution']}")
    print(
        f"has_bridge_distribution: {summary['has_bridge_distribution']['counts']} "
        f"(true_ratio={summary['has_bridge_distribution']['true_ratio']:.4f})"
    )

    print("\nRepresentative strong bridge-like examples:")
    if strong_examples:
        for ex in strong_examples:
            print(
                f"- sample={ex['sample_id']} he={ex['hyperedge_id']} "
                f"score={ex['score']} anchor={ex['anchor']} has_bridge={ex['has_bridge']} "
                f"text={ex['text_preview']}"
            )
    else:
        print("- none found with current thresholds")

    print("\nRepresentative weak/noisy examples:")
    if weak_examples:
        for ex in weak_examples:
            print(
                f"- sample={ex['sample_id']} he={ex['hyperedge_id']} "
                f"score={ex['score']} anchor={ex['anchor']} has_bridge={ex['has_bridge']} "
                f"text={ex['text_preview']}"
            )
    else:
        print("- none found with current thresholds")

    print(f"\nSaved summary JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()

