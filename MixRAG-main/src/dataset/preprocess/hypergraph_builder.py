import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Set

import pandas as pd
import torch


HyperedgeDict = Dict[str, Any]


@dataclass
class HypergraphPayload:
    hyperedges: List[HyperedgeDict]
    hyperedge_text: Dict[int, str]
    node2hyperedge: Dict[int, List[int]]
    incidence: torch.Tensor  # [num_hyperedges, num_nodes] binary

    def to_serializable(self) -> Tuple[List[HyperedgeDict], Dict[str, str], Dict[str, List[int]]]:
        hyperedge_text = {str(k): v for k, v in self.hyperedge_text.items()}
        node2hyperedge = {str(k): v for k, v in self.node2hyperedge.items()}
        return self.hyperedges, hyperedge_text, node2hyperedge


class HypergraphBuilder:
    """
    Minimal v0 hypergraph builder for ExplaGraphs.

    Heuristic:
    - Mine short directed reasoning chains of length 2 or 3 edges from edges.csv.
    - Each chain becomes one hyperedge with:
      - node_ids along the chain (preserving original node_id integers)
      - edge_records preserving original (src, edge_attr, dst)
      - human-readable text constructed from node_attr and edge_attr.
    """

    def __init__(
        self,
        top_k: int = 5,
        max_hyperedges: int = 200,
        max_outgoing_per_node: int = 50,
        chain_lengths: Tuple[int, ...] = (2, 3),
        min_token_overlap: int = 1,
    ):
        self.top_k = top_k
        self.max_hyperedges = max_hyperedges
        self.max_outgoing_per_node = max_outgoing_per_node
        self.chain_lengths = chain_lengths
        self.min_token_overlap = min_token_overlap

        self._stopwords = {
            "a", "an", "the", "and", "or", "but", "if", "then", "else", "because", "so",
            "of", "to", "in", "on", "for", "with", "as", "at", "by", "from", "into", "over",
            "is", "are", "was", "were", "be", "been", "being",
            "this", "that", "these", "those", "it", "its", "they", "them", "their",
            "i", "you", "we", "he", "she", "his", "her", "our", "your",
            "do", "does", "did", "doing",
            "not", "no", "nor",
        }

    def build_from_csv(
        self,
        nodes_csv_path: str,
        edges_csv_path: str,
        *,
        arg1: str = "",
        arg2: str = "",
        question: str = "",
    ) -> HypergraphPayload:
        nodes_df = pd.read_csv(nodes_csv_path)
        edges_df = pd.read_csv(edges_csv_path)

        if len(nodes_df) == 0:
            incidence = torch.zeros((0, 0), dtype=torch.uint8)
            return HypergraphPayload(hyperedges=[], hyperedge_text={}, node2hyperedge={}, incidence=incidence)

        node_attr = self._make_node_attr_map(nodes_df)
        edges = self._normalize_edges(edges_df)
        num_nodes = int(nodes_df["node_id"].max()) + 1 if "node_id" in nodes_df.columns else len(nodes_df)

        chains = self._mine_chains(edges, chain_lengths=self.chain_lengths)

        arg1_tokens = self._tokens(arg1)
        arg2_tokens = self._tokens(arg2)
        node_tokens = {nid: self._tokens(txt) for nid, txt in node_attr.items()}
        anchored_a1 = {nid for nid, toks in node_tokens.items() if self._overlap(toks, arg1_tokens) >= self.min_token_overlap}
        anchored_a2 = {nid for nid, toks in node_tokens.items() if self._overlap(toks, arg2_tokens) >= self.min_token_overlap}

        scored = []
        for edge_chain in chains[: self.max_hyperedges]:
            feats = self._chain_features(edge_chain, anchored_a1, anchored_a2)
            score = self._score_chain(edge_chain, feats)
            scored.append((score, feats, edge_chain))

        scored.sort(key=lambda x: (-x[0], len(x[2]), x[2]))

        selected = self._select_topk_with_pruning(scored, top_k=self.top_k)
        if not selected:
            selected = self._fallback_keep_one(scored, edges)

        hyperedges: List[HyperedgeDict] = []
        hyperedge_text: Dict[int, str] = {}
        node2hyperedge: Dict[int, List[int]] = {}

        for hid, (score, feats, edge_chain) in enumerate(selected):
            edge_records = [{"src": int(s), "edge_attr": str(r), "dst": int(t)} for (s, r, t) in edge_chain]
            node_ids = self._nodes_from_edge_chain(edge_chain)
            node_attrs = [node_attr.get(nid, f"node_id={nid}") for nid in node_ids]
            text = self._chain_to_text(edge_chain, node_attr)

            hyperedge: HyperedgeDict = {
                "hyperedge_id": int(hid),
                "node_ids": [int(x) for x in node_ids],
                "node_attrs": [str(x) for x in node_attrs],
                "edge_records": edge_records,
                "text": text,
                "type": "reasoning_chain",
                "score": float(score),
                "anchor": feats["coverage"],
                "has_bridge": bool(feats["has_bridge"]),
            }
            hyperedges.append(hyperedge)
            hyperedge_text[hid] = text

            for nid in node_ids:
                node2hyperedge.setdefault(int(nid), []).append(int(hid))

        incidence = torch.zeros((len(hyperedges), num_nodes), dtype=torch.uint8)
        for he in hyperedges:
            hid = int(he["hyperedge_id"])
            for nid in he["node_ids"]:
                if 0 <= int(nid) < num_nodes:
                    incidence[hid, int(nid)] = 1

        return HypergraphPayload(
            hyperedges=hyperedges,
            hyperedge_text=hyperedge_text,
            node2hyperedge=node2hyperedge,
            incidence=incidence,
        )

    def _make_node_attr_map(self, nodes_df: pd.DataFrame) -> Dict[int, str]:
        if "node_id" in nodes_df.columns and "node_attr" in nodes_df.columns:
            return {int(r["node_id"]): str(r["node_attr"]) for _, r in nodes_df.iterrows()}
        if "node_id" in nodes_df.columns and "node_attr" not in nodes_df.columns:
            return {int(r["node_id"]): str(r.to_dict()) for _, r in nodes_df.iterrows()}
        return {int(i): str(r.to_dict()) for i, (_, r) in enumerate(nodes_df.iterrows())}

    def _normalize_edges(self, edges_df: pd.DataFrame) -> List[Tuple[int, str, int]]:
        if len(edges_df) == 0:
            return []
        cols = set(edges_df.columns)
        if not {"src", "edge_attr", "dst"}.issubset(cols):
            raise ValueError(f"edges csv must have columns src, edge_attr, dst; got {edges_df.columns.tolist()}")
        edges: List[Tuple[int, str, int]] = []
        for _, r in edges_df.iterrows():
            edges.append((int(r["src"]), str(r["edge_attr"]), int(r["dst"])))
        return edges

    def _mine_chains(
        self,
        edges: List[Tuple[int, str, int]],
        chain_lengths: Tuple[int, ...] = (2, 3),
    ) -> List[List[Tuple[int, str, int]]]:
        if not edges:
            return []

        outgoing: Dict[int, List[Tuple[int, str, int]]] = {}
        for (s, r, t) in edges:
            outgoing.setdefault(s, []).append((s, r, t))

        for s in list(outgoing.keys()):
            if len(outgoing[s]) > self.max_outgoing_per_node:
                outgoing[s] = outgoing[s][: self.max_outgoing_per_node]

        chains: List[List[Tuple[int, str, int]]] = []
        seen = set()

        def add_chain(chain: List[Tuple[int, str, int]]) -> None:
            key = tuple(chain)
            if key in seen:
                return
            seen.add(key)
            chains.append(chain)

        for (s1, r1, t1) in edges:
            if 2 in chain_lengths:
                for (s2, r2, t2) in outgoing.get(t1, []):
                    if s2 != t1:
                        continue
                    add_chain([(s1, r1, t1), (s2, r2, t2)])
                    if len(chains) >= self.max_hyperedges:
                        return chains

            if 3 in chain_lengths:
                for (s2, r2, t2) in outgoing.get(t1, []):
                    if s2 != t1:
                        continue
                    for (s3, r3, t3) in outgoing.get(t2, []):
                        if s3 != t2:
                            continue
                        add_chain([(s1, r1, t1), (s2, r2, t2), (s3, r3, t3)])
                        if len(chains) >= self.max_hyperedges:
                            return chains

        return chains

    def _nodes_from_edge_chain(self, edge_chain: List[Tuple[int, str, int]]) -> List[int]:
        if not edge_chain:
            return []
        nodes = [int(edge_chain[0][0])]
        for (s, _, t) in edge_chain:
            if nodes[-1] != int(s):
                nodes.append(int(s))
            nodes.append(int(t))
        dedup: List[int] = []
        for n in nodes:
            if not dedup or dedup[-1] != n:
                dedup.append(n)
        return dedup

    def _chain_to_text(self, edge_chain: List[Tuple[int, str, int]], node_attr: Dict[int, str]) -> str:
        parts: List[str] = []
        for i, (s, r, t) in enumerate(edge_chain):
            s_txt = node_attr.get(int(s), f"node_id={int(s)}")
            t_txt = node_attr.get(int(t), f"node_id={int(t)}")
            if i == 0:
                parts.append(s_txt)
            parts.append(f"--[{str(r)}]-->")
            parts.append(t_txt)
        return " ".join(parts)

    def _tokens(self, text: str) -> Set[str]:
        if text is None:
            return set()
        raw = "".join([c.lower() if c.isalnum() else " " for c in str(text)])
        toks = [t for t in raw.split() if t and t not in self._stopwords and len(t) > 1]
        return set(toks)

    def _overlap(self, a: Set[str], b: Set[str]) -> int:
        if not a or not b:
            return 0
        return len(a.intersection(b))

    def _coverage_rank(self, coverage: str) -> int:
        if coverage == "both":
            return 2
        if coverage in ("only_a1", "only_a2"):
            return 1
        return 0

    def _chain_features(self, edge_chain: List[Tuple[int, str, int]], anchored_a1: Set[int], anchored_a2: Set[int]) -> Dict[str, Any]:
        node_ids = self._nodes_from_edge_chain(edge_chain)
        touches_a1 = any(int(n) in anchored_a1 for n in node_ids)
        touches_a2 = any(int(n) in anchored_a2 for n in node_ids)

        if touches_a1 and touches_a2:
            coverage = "both"
        elif touches_a1:
            coverage = "only_a1"
        elif touches_a2:
            coverage = "only_a2"
        else:
            coverage = "neither"

        anchored_nodes: Set[int] = set()
        for n in node_ids:
            ni = int(n)
            if (ni in anchored_a1) or (ni in anchored_a2):
                anchored_nodes.add(ni)

        has_bridge = False
        if len(node_ids) >= 3 and touches_a1 and touches_a2:
            internal = [int(n) for n in node_ids[1:-1]]
            for n in internal:
                if n not in anchored_a1 and n not in anchored_a2:
                    has_bridge = True
                    break

        return {
            "coverage": coverage,
            "anchored_nodes": anchored_nodes,
            "has_bridge": has_bridge,
            "touches_a1": touches_a1,
            "touches_a2": touches_a2,
        }

    def _score_chain(self, edge_chain: List[Tuple[int, str, int]], feats: Dict[str, Any]) -> float:
        score = 0.0
        if feats["coverage"] == "both":
            score += 6.0
        elif feats["coverage"] in ("only_a1", "only_a2"):
            score += 3.0

        score += float(min(len(feats["anchored_nodes"]), 4)) * 1.0
        if feats["has_bridge"]:
            score += 2.0
        return score

    def _is_subchain(self, chain2: List[Tuple[int, str, int]], chain3: List[Tuple[int, str, int]]) -> bool:
        if len(chain2) != 2 or len(chain3) != 3:
            return False
        return chain2 == chain3[:2] or chain2 == chain3[1:]

    def _select_topk_with_pruning(
        self,
        scored: List[Tuple[float, Dict[str, Any], List[Tuple[int, str, int]]]],
        top_k: int,
    ) -> List[Tuple[float, Dict[str, Any], List[Tuple[int, str, int]]]]:
        if not scored:
            return []

        # Drop "neither" by default.
        candidates = [x for x in scored if x[1]["coverage"] != "neither"]
        if not candidates:
            candidates = scored[:]

        # Dedup by node set (keep first since candidates are already sorted).
        best_by_nodeset: Dict[Tuple[int, ...], Tuple[float, Dict[str, Any], List[Tuple[int, str, int]]]] = {}
        for score, feats, chain in candidates:
            nodeset = tuple(sorted(set(self._nodes_from_edge_chain(chain))))
            if nodeset not in best_by_nodeset:
                best_by_nodeset[nodeset] = (score, feats, chain)

        uniq = list(best_by_nodeset.values())
        uniq.sort(key=lambda x: (-x[0], len(x[2]), x[2]))

        # Conditional containment pruning:
        # Drop a 2-edge chain contained in a 3-edge chain only if:
        #  - score3 >= score2
        #  - coverage_rank3 >= coverage_rank2
        triples = [(s, f, c) for (s, f, c) in uniq if len(c) == 3]
        doubles = [(s, f, c) for (s, f, c) in uniq if len(c) == 2]

        drop = set()
        for s2, f2, c2 in doubles:
            for s3, f3, c3 in triples:
                if self._is_subchain(c2, c3):
                    if (s3 >= s2) and (self._coverage_rank(f3["coverage"]) >= self._coverage_rank(f2["coverage"])):
                        drop.add(tuple(c2))
                        break

        pruned = [x for x in uniq if tuple(x[2]) not in drop]
        pruned.sort(key=lambda x: (-x[0], len(x[2]), x[2]))

        return pruned[: int(top_k)]

    def _fallback_keep_one(
        self,
        scored: List[Tuple[float, Dict[str, Any], List[Tuple[int, str, int]]]],
        edges: List[Tuple[int, str, int]],
    ) -> List[Tuple[float, Dict[str, Any], List[Tuple[int, str, int]]]]:
        if scored:
            return [scored[0]]
        if edges:
            chain = [edges[0]]
            feats = {"coverage": "neither", "anchored_nodes": set(), "has_bridge": False, "touches_a1": False, "touches_a2": False}
            return [(0.0, feats, chain)]
        return []


def save_payload(
    payload: HypergraphPayload,
    hyperedges_json_path: str,
    hyperedge_text_json_path: str,
    node2hyperedge_json_path: str,
    incidence_pt_path: str,
) -> None:
    hyperedges, hyperedge_text, node2hyperedge = payload.to_serializable()
    with open(hyperedges_json_path, "w", encoding="utf-8") as f:
        json.dump(hyperedges, f, ensure_ascii=False, indent=2)
    with open(hyperedge_text_json_path, "w", encoding="utf-8") as f:
        json.dump(hyperedge_text, f, ensure_ascii=False, indent=2)
    with open(node2hyperedge_json_path, "w", encoding="utf-8") as f:
        json.dump(node2hyperedge, f, ensure_ascii=False, indent=2)
    torch.save(payload.incidence, incidence_pt_path)


def load_payload(
    hyperedges_json_path: str,
    hyperedge_text_json_path: str,
    node2hyperedge_json_path: str,
    incidence_pt_path: str,
) -> HypergraphPayload:
    with open(hyperedges_json_path, "r", encoding="utf-8") as f:
        hyperedges = json.load(f)
    with open(hyperedge_text_json_path, "r", encoding="utf-8") as f:
        hyperedge_text_raw = json.load(f)
    with open(node2hyperedge_json_path, "r", encoding="utf-8") as f:
        node2hyperedge_raw = json.load(f)
    incidence = torch.load(incidence_pt_path, weights_only=False)

    hyperedge_text = {int(k): str(v) for k, v in hyperedge_text_raw.items()}
    node2hyperedge = {int(k): [int(x) for x in v] for k, v in node2hyperedge_raw.items()}
    return HypergraphPayload(
        hyperedges=hyperedges,
        hyperedge_text=hyperedge_text,
        node2hyperedge=node2hyperedge,
        incidence=incidence,
    )

