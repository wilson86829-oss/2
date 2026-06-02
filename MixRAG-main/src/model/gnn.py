import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TransformerConv, GATConv
from torch_geometric.nn import MessagePassing
from torch.nn import Linear
from torch import Tensor
from torch_geometric.typing import Adj, OptTensor
from torch_geometric.utils import add_self_loops, degree, segregate_self_loops
from torch.nn import ModuleList, BatchNorm1d
import torch.nn as nn
from torch.autograd import Function
from torch_geometric.data import Batch
from torch_scatter import scatter_mean

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class MOEGNN(nn.Module):
    """Enhanced Mixture-of-Experts GNN with Graph-Aware Gating"""
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        num_heads=-1,
        k=100,
        temperature=0.1,
        moe_expert_only=0,
        moe_disable_expert3=0,
        moe_disable_expert1=0,
        expert2_repair_mode="none",
        expert2_residual_beta=0.22,
        expert2_fallback_h_ref=8.0,
        expert2_fallback_m_ref=8.0,
        expert2_fallback_max_beta=0.38,
        expert2_fallback_d_ref=8.0,
        expert2_hyperedge_match_mode="topology",
    ):
        super().__init__()
        self.moe_expert_only = moe_expert_only
        self.moe_disable_expert3 = int(moe_disable_expert3)
        self.moe_disable_expert1 = int(moe_disable_expert1)

        self.expert1 = DifferentiableNodeSampler_SubgraphSampler(
            in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads, k, temperature
        )

        self.expert2 = DifferentiableEdgeSampler(
            in_channels,
            hidden_channels,
            out_channels,
            num_layers,
            dropout,
            num_heads,
            k,
            temperature,
            repair_mode=expert2_repair_mode,
            residual_beta=expert2_residual_beta,
            fallback_h_ref=expert2_fallback_h_ref,
            fallback_m_ref=expert2_fallback_m_ref,
            fallback_max_beta=expert2_fallback_max_beta,
            fallback_d_ref=expert2_fallback_d_ref,
            hyperedge_match_mode=expert2_hyperedge_match_mode,
        )

        self.expert3 = SubgraphSampler_TAONA(in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads)

        # Enhanced graph-aware gating network
        self.gate_gcn = GCNConv(in_channels, hidden_channels)
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_channels + hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 3),
            nn.Softmax(dim=-1)
        )
        
        # Output projection layer
        self.output_proj = nn.Linear(out_channels, out_channels)
        self.dropout = dropout

    def forward(self, graph, query, hyperedges=None):
        eid = self.moe_expert_only
        if eid in (1, 2, 3):
            if eid == 1:
                out1, _ = self.expert1(graph, query)
                raw = out1
            elif eid == 2:
                out2, _ = self.expert2(graph, query, hyperedges=hyperedges)
                raw = out2
            else:
                out3, _ = self.expert3(graph.x, graph.edge_index.long(), graph.edge_attr)
                raw = out3
            gw = torch.zeros(raw.shape[0], 3, device=raw.device, dtype=raw.dtype)
            gw[:, eid - 1] = 1.0
            out = F.relu(self.output_proj(raw))
            out = F.dropout(out, p=self.dropout, training=self.training)
            return out, gw

        # Graph-aware gating computation
        gcn_features = F.relu(self.gate_gcn(graph.x, graph.edge_index))
        gcn_features = F.dropout(gcn_features, p=self.dropout, training=self.training)
        gate_input = torch.cat([graph.x, gcn_features], dim=-1)
        gate_weights = self.gate_mlp(gate_input)

        e1_off = self.moe_disable_expert1
        e3_off = self.moe_disable_expert3
        if e1_off and e3_off:
            raise ValueError("moe_disable_expert1 and moe_disable_expert3 cannot both be 1 in full MOE mode")

        if not e1_off and not e3_off:
            out1, _ = self.expert1(graph, query)
            out2, _ = self.expert2(graph, query, hyperedges=hyperedges)
            out3, _ = self.expert3(graph.x, graph.edge_index.long(), graph.edge_attr)
            expert_outputs = torch.stack([out1, out2, out3], dim=1)
            out = torch.sum(expert_outputs * gate_weights.unsqueeze(-1), dim=1)
        elif e3_off:
            out1, _ = self.expert1(graph, query)
            out2, _ = self.expert2(graph, query, hyperedges=hyperedges)
            gw12 = gate_weights[:, :2]
            s = gw12.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            gw12 = gw12 / s
            expert_outputs = torch.stack([out1, out2], dim=1)
            out = torch.sum(expert_outputs * gw12.unsqueeze(-1), dim=1)
            gate_weights = torch.cat(
                [gw12, torch.zeros(out1.size(0), 1, device=out1.device, dtype=out1.dtype)],
                dim=-1,
            )
        else:
            # e1_off: expert2 + expert3 only; gate dims 1–2 renormalized
            out2, _ = self.expert2(graph, query, hyperedges=hyperedges)
            out3, _ = self.expert3(graph.x, graph.edge_index.long(), graph.edge_attr)
            gw23 = gate_weights[:, 1:3]
            s = gw23.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            gw23 = gw23 / s
            expert_outputs = torch.stack([out2, out3], dim=1)
            out = torch.sum(expert_outputs * gw23.unsqueeze(-1), dim=1)
            gate_weights = torch.cat(
                [
                    torch.zeros(out2.size(0), 1, device=out2.device, dtype=out2.dtype),
                    gw23,
                ],
                dim=-1,
            )

        out = F.relu(self.output_proj(out))
        out = F.dropout(out, p=self.dropout, training=self.training)

        return out, gate_weights


class DifferentiableTopK(Function):
    """
    Differentiable top-k sampling with Gumbel-Softmax straight-through estimator.
    Forward: Hard top-k selection
    Backward: Gradient approximation using sigmoid relaxation
    """
    @staticmethod
    def forward(ctx, logits, k, temperature=1.0):
        # Add Gumbel noise
        U = torch.rand_like(logits)
        gumbel_noise = -torch.log(-torch.log(U + 1e-8) + 1e-8)
        perturbed_logits = logits + gumbel_noise
        
        # Sample hard top-k mask
        topk_vals, topk_idx = torch.topk(perturbed_logits, k)
        mask_hard = torch.zeros_like(logits)
        mask_hard.scatter_(0, topk_idx, 1.0)
        
        # Save for backward
        ctx.temperature = temperature
        ctx.save_for_backward(logits, topk_vals)
        return mask_hard

    @staticmethod
    def backward(ctx, grad_output):
        logits, topk_vals = ctx.saved_tensors
        temperature = ctx.temperature
        
        # Create soft relaxation: sigmoid((logits - threshold)/temperature)
        threshold = topk_vals[-1]  # k-th value
        soft_mask = torch.sigmoid((logits - threshold.detach()) / temperature)
        
        # Compute gradient approximation
        grad_soft = soft_mask * (1 - soft_mask) / temperature
        grad_logits = grad_output * grad_soft
        
        return grad_logits, None, None

class DifferentiableNodeSampler_SubgraphSampler(nn.Module):
    """End-to-end differentiable subgraph sampler for PyTorch Geometric"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=-1, k=100, temperature=0.1):
        super().__init__()
        self.k = k
        self.temperature = temperature

        query_dim = in_channels
        
        # Node-query scoring network
        self.scorer = nn.Sequential(
            nn.Linear(in_channels + query_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )
        
        # GNN encoder (using torch_geometric-style layers)
        # self.gnn = GraphTransformer(in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads)
        self.gnn = SubgraphSampler_TAONA(in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads)
    
    def forward(self, graph, query):
        """
        Args:
            graph: PyG Batch object with:
                x: Node features [total_nodes, node_feat_dim]
                batch: Batch vector [total_nodes]
                edge_index: Graph connectivity [2, num_edges]
            query: Query embedding [batch_size, query_dim]
            
        Returns:
            graph_embeds: Graph embeddings [batch_size, hidden_dim]
            subgraph_mask: Selected node mask [total_nodes]
        """
        # 1. Expand query to match each node
        batch_size = query.size(0)
        expanded_query = query[graph.batch].squeeze(1)  # [total_nodes, query_dim]
        
        # 2. Compute node scores
        scorer_input = torch.cat([graph.x, expanded_query], dim=-1)
        logits = self.scorer(scorer_input).squeeze(-1)  # [total_nodes]
        
        # 3. Differentiable top-k sampling per graph
        subgraph_mask = torch.zeros_like(logits)
        for i in range(batch_size):
            # Get nodes belonging to this graph
            graph_mask = (graph.batch == i)
            graph_logits = logits[graph_mask]
            
            if graph_logits.numel() > 0:
                # Apply top-k sampling for this graph
                k_val = min(self.k, graph_logits.numel())
                graph_mask_vals = DifferentiableTopK.apply(graph_logits, k_val, self.temperature)
                subgraph_mask[graph_mask] = graph_mask_vals
        
        # 4. Mask node features
        masked_feats = graph.x * subgraph_mask.unsqueeze(-1)  # [total_nodes, D]
        
        # 5. Run GNN on masked features
        # Note: We're using the original graph structure, but with masked features
        x, _ = self.gnn(masked_feats, graph.edge_index.long(), graph.edge_attr)
        
        # 6. Pool node embeddings (mean pooling per graph)
        #graph_embeds = scatter_mean(x, graph.batch, dim=0)  # [batch_size, hidden_dim]
        
        return x, _ 


class DifferentiableEdgeSampler(nn.Module):
    """Differentiable edge-level subgraph sampler for PyTorch Geometric"""
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        num_heads=-1,
        k=100,
        temperature=0.1,
        repair_mode="none",
        residual_beta=0.22,
        fallback_h_ref=8.0,
        fallback_m_ref=8.0,
        fallback_max_beta=0.38,
        fallback_d_ref=8.0,
        hyperedge_match_mode="topology",
    ):
        super().__init__()
        self.k = k
        self.temperature = temperature
        self._last_hyperedge_alignment_hits = 0
        self._last_hyperedge_relation_attr_uses = 0
        self._last_hyperedge_relation_disambiguations = 0
        self.hyperedge_match_mode = (
            hyperedge_match_mode
            if hyperedge_match_mode in ("topology", "relation_aware")
            else "topology"
        )
        self.repair_mode = repair_mode if repair_mode in (
            "none",
            "e2_residual_blend",
            "e2_low_align_fallback",
        ) else "none"
        self.residual_beta = float(residual_beta)
        self.fallback_h_ref = max(float(fallback_h_ref), 1e-6)
        self.fallback_m_ref = max(float(fallback_m_ref), 1e-6)
        self.fallback_max_beta = float(fallback_max_beta)
        self.fallback_d_ref = max(float(fallback_d_ref), 1e-6)

        # Edge scoring MLP (we'll use source and target node features + query)
        self.edge_scorer = nn.Sequential(
            nn.Linear(in_channels * 2 + in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )

        #self.gnn = GraphTransformer(in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads)
        self.gnn = SubgraphSampler_TAONA(in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads)

    def _forward_baseline_edge_path(self, graph, query, x, edge_index, batch, batch_size):
        """Original expert2 path when hyperedges are not used (edge scorer + top-k + GNN)."""
        src_feats = x[edge_index[0]]
        dst_feats = x[edge_index[1]]
        query_expand = query[batch[edge_index[0]]].squeeze(1)

        edge_input = torch.cat([src_feats, dst_feats, query_expand], dim=-1)
        edge_logits = self.edge_scorer(edge_input).squeeze(-1)

        edge_mask = torch.zeros_like(edge_logits)
        for i in range(batch_size):
            edge_mask_i = (batch[edge_index[0]] == i)
            logits_i = edge_logits[edge_mask_i]
            if logits_i.numel() > 0:
                k_val = min(self.k, logits_i.numel())
                edge_mask_vals = DifferentiableTopK.apply(logits_i, k_val, self.temperature)
                edge_mask[edge_mask_i] = edge_mask_vals

        masked_edge_weights = edge_mask.unsqueeze(-1) * graph.edge_attr if graph.edge_attr is not None else edge_mask.unsqueeze(-1)
        out, _ = self.gnn(x, edge_index, masked_edge_weights)
        return out, edge_mask

    def forward(self, graph, query, hyperedges=None):
        x, edge_index, batch = graph.x, graph.edge_index, graph.batch
        batch_size = query.size(0)

        hyperedge_mask = self._build_hyperedge_edge_mask(graph, hyperedges, batch_size)
        if hyperedge_mask is not None and hyperedge_mask.sum().item() > 0:
            edge_mask = hyperedge_mask.to(x.dtype)
            masked_edge_weights = edge_mask.unsqueeze(-1) * graph.edge_attr if graph.edge_attr is not None else edge_mask.unsqueeze(-1)
            out_hyper, _ = self.gnn(x, edge_index, masked_edge_weights)

            if self.repair_mode == "none":
                return out_hyper, edge_mask

            out_base, _ = self._forward_baseline_edge_path(graph, query, x, edge_index, batch, batch_size)

            if self.repair_mode == "e2_residual_blend":
                b = self.residual_beta
                b = max(0.0, min(1.0, b))
                out = (1.0 - b) * out_hyper + b * out_base
                return out, edge_mask

            if self.repair_mode == "e2_low_align_fallback":
                h = float(self._last_hyperedge_alignment_hits)
                m = float(hyperedge_mask.sum().item())
                t = min(1.0, h / self.fallback_h_ref) * min(1.0, m / self.fallback_m_ref)
                # relation_aware only: reward successful parallel-edge disambiguation (expert2-only).
                if self.hyperedge_match_mode == "relation_aware":
                    d = float(self._last_hyperedge_relation_disambiguations)
                    if d > 0.0:
                        t_d = min(1.0, d / self.fallback_d_ref)
                        t = min(1.0, t + t_d * (1.0 - t))
                be = self.fallback_max_beta * (1.0 - t)
                be = max(0.0, min(1.0, be))
                out = (1.0 - be) * out_hyper + be * out_base
                return out, edge_mask

            return out_hyper, edge_mask

        return self._forward_baseline_edge_path(graph, query, x, edge_index, batch, batch_size)

    @staticmethod
    def _normalize_relation_str(val):
        if val is None:
            return ""
        return str(val).strip().lower()

    def _per_sample_edge_relations(self, graph, batch_size):
        """Batched graphs: graph.edge_relation is a length-batch_size list of per-edge relation strings."""
        er = getattr(graph, "edge_relation", None)
        if er is None:
            return [None] * batch_size
        if not isinstance(er, list) or len(er) != batch_size:
            return [None] * batch_size
        out = []
        for i in range(batch_size):
            sub = er[i]
            if not isinstance(sub, (list, tuple)):
                out.append(None)
                continue
            out.append(["" if x is None else str(x) for x in sub])
        return out

    def _build_hyperedge_edge_mask(self, graph, hyperedges, batch_size):
        """
        Build a deterministic batched edge mask from hyperedges payload.
        Modes (hyperedge_match_mode):
          topology: match edge_records by (src, dst) only; skip ambiguous (src, dst).
          relation_aware: same, but if graph.edge_relation aligns per edge, use record
            edge_attr (normalized string) to disambiguate multi-edges and to reject
            unique (src, dst) edges whose relation label disagrees with the record.
        Returns:
          Tensor [num_edges] with 0/1, or None if payload unusable/no matches.
        """
        self._last_hyperedge_alignment_hits = 0
        self._last_hyperedge_relation_attr_uses = 0
        self._last_hyperedge_relation_disambiguations = 0
        if hyperedges is None:
            return None
        if not isinstance(hyperedges, list) or len(hyperedges) != batch_size:
            return None

        edge_index = graph.edge_index
        num_edges = edge_index.size(1)
        edge_sample = graph.batch[edge_index[0]]

        # Build per-sample edge indices and deterministic local lookup.
        per_sample_edge_idx = []
        edge_offsets = []
        local_lookups = []
        for i in range(batch_size):
            idx = (edge_sample == i).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                per_sample_edge_idx.append(idx)
                edge_offsets.append(0)
                local_lookups.append({})
                continue
            per_sample_edge_idx.append(idx)
            edge_offsets.append(int(idx.min().item()))

            local_lookup = {}
            for local_pos, global_eid in enumerate(idx.tolist()):
                src = int(edge_index[0, global_eid].item())
                dst = int(edge_index[1, global_eid].item())
                key = (src, dst)
                local_lookup.setdefault(key, []).append(local_pos)
            local_lookups.append(local_lookup)

        sample_edge_rels = self._per_sample_edge_relations(graph, batch_size)

        edge_mask = torch.zeros(num_edges, device=edge_index.device, dtype=torch.float32)
        valid_match_count = 0

        for i in range(batch_size):
            sample_h = hyperedges[i]
            if not isinstance(sample_h, list) or len(sample_h) == 0:
                continue
            idx = per_sample_edge_idx[i]
            if idx.numel() == 0:
                continue
            lookup = local_lookups[i]
            offset = edge_offsets[i]
            rels_list = sample_edge_rels[i]
            use_rel = (
                self.hyperedge_match_mode == "relation_aware"
                and isinstance(rels_list, list)
                and len(rels_list) == int(idx.numel())
            )

            for h in sample_h:
                if not isinstance(h, dict):
                    continue
                edge_records = h.get("edge_records", None)
                if not isinstance(edge_records, list):
                    continue
                for rec in edge_records:
                    if not isinstance(rec, dict):
                        continue
                    if "src" not in rec or "dst" not in rec:
                        continue
                    try:
                        src = int(rec["src"])
                        dst = int(rec["dst"])
                    except Exception:
                        continue

                    candidates = lookup.get((src, dst), [])
                    rec_rel_norm = self._normalize_relation_str(rec.get("edge_attr", ""))

                    if not use_rel:
                        if len(candidates) != 1:
                            continue
                        picked = int(candidates[0])
                    elif rec_rel_norm == "":
                        if len(candidates) != 1:
                            continue
                        picked = int(candidates[0])
                    else:
                        self._last_hyperedge_relation_attr_uses += 1
                        matched = [
                            int(c)
                            for c in candidates
                            if self._normalize_relation_str(rels_list[int(c)]) == rec_rel_norm
                        ]
                        if len(matched) != 1:
                            continue
                        picked = matched[0]
                        if len(candidates) > 1:
                            self._last_hyperedge_relation_disambiguations += 1

                    global_eid = offset + picked
                    if 0 <= global_eid < num_edges:
                        edge_mask[global_eid] = 1.0
                        valid_match_count += 1

        if valid_match_count == 0:
            return None
        self._last_hyperedge_alignment_hits = int(valid_match_count)
        return edge_mask


class QueryAwareGNNConv(MessagePassing):
    def __init__(self, in_dim: int, edge_dim: int, query_dim: int, out_dim: int, dropout: float = 0.0, **kwargs):
        kwargs.setdefault('aggr', 'add')
        super(QueryAwareGNNConv, self).__init__(**kwargs)
        self.in_dim = in_dim
        self.edge_dim = edge_dim
        self.query_dim = query_dim
        self.out_dim = out_dim
        self.dropout = dropout

        # Query-conditioned linear transformations
        self.alpha_linear = Linear(in_dim + query_dim, 1, bias=True)
        self.beta_linear = Linear(in_dim + query_dim, 1, bias=True)
        self.gamma_linear = Linear(edge_dim + query_dim, 1, bias=True)
        self.msg_linear = Linear(2 * in_dim + edge_dim + query_dim, out_dim, bias=True)
        
        self.reset_parameters()

    def reset_parameters(self):
        self.alpha_linear.reset_parameters()
        self.beta_linear.reset_parameters()
        self.gamma_linear.reset_parameters()
        self.msg_linear.reset_parameters()

    def forward(self, x: Tensor, edge_index: Adj, edge_attr: Tensor, query: Tensor):
        # Broadcast query to nodes and edges
        num_nodes = x.size(0)
        num_edges = edge_attr.size(0)
        node_query = query.expand(num_nodes, self.query_dim)
        edge_query = query.expand(num_edges, self.query_dim)

        # Compute attention parameters α, β, γ
        alpha = self.alpha_linear(torch.cat([x, node_query], dim=-1))
        beta = self.beta_linear(torch.cat([x, node_query], dim=-1))
        gamma = self.gamma_linear(torch.cat([edge_attr, edge_query], dim=-1))

        # Compute normalization
        row, col = edge_index
        deg = degree(col, num_nodes, dtype=x.dtype)
        deg_inv = deg.pow(-1).replace_(torch.isinf(deg_inv), 0)
        norm = deg_inv[col]
        
        # Propagate messages
        return self.propagate(
            edge_index, 
            x=x, 
            edge_attr=edge_attr,
            edge_query=edge_query,
            alpha=alpha, 
            beta=beta,
            gamma=gamma,
            norm=norm.view(-1, 1),
            size=(num_nodes, num_nodes)
        )

    def message(self, x_i: Tensor, x_j: Tensor, edge_attr: Tensor, 
                alpha_i: Tensor, alpha_j: Tensor, beta_i: Tensor, beta_j: Tensor, 
                gamma: Tensor, edge_query: Tensor, norm: Tensor) -> Tensor:
        # Compute attention weights ζ = tanh(α_i + γ_ij - β_j)
        zeta = torch.tanh(alpha_j + gamma - beta_i)
        
        # Create message input: [x_j, x_i, edge_attr, query]
        msg_input = torch.cat([x_j, x_i, edge_attr, edge_query], dim=-1)
        message = self.msg_linear(msg_input)
        
        return norm * zeta * message


class QueryAwareGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, query_dim, num_layers, dropout):
        super(QueryAwareGNN, self).__init__()
        self.convs = ModuleList()
        self.bns = ModuleList()
        self.query_dim = query_dim
        
        # First layer
        self.convs.append(
            QueryAwareGNNConv(
                in_dim=in_channels,
                edge_dim=in_channels,  # Assuming edge_dim same as node_dim
                query_dim=query_dim,
                out_dim=hidden_channels
            )
        )
        self.bns.append(BatchNorm1d(hidden_channels))
        
        # Intermediate layers
        for _ in range(num_layers - 2):
            self.convs.append(
                QueryAwareGNNConv(
                    in_dim=hidden_channels,
                    edge_dim=in_channels,
                    query_dim=query_dim,
                    out_dim=hidden_channels
                )
            )
            self.bns.append(BatchNorm1d(hidden_channels))
        
        # Final layer
        self.convs.append(
            QueryAwareGNNConv(
                in_dim=hidden_channels,
                edge_dim=in_channels,
                query_dim=query_dim,
                out_dim=out_channels
            )
        )
        
        self.dropout = dropout

    def forward(self, x: Tensor, edge_index: Adj, edge_attr: Tensor, query: Tensor) -> Tensor:
        # Ensure query has 2D shape [1, query_dim]
        if query.dim() == 1:
            query = query.unsqueeze(0)
            
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_attr, query)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.convs[-1](x, edge_index, edge_attr, query)
        return x


class TaonaConv(MessagePassing):
    def __init__(self, in_dim: int, edge_dim: int, out_dim: int, dropout: float = 0.0, **kwargs):
        kwargs.setdefault('aggr', 'add')
        super(TaonaConv, self).__init__(**kwargs)
        self.in_dim = in_dim
        self.edge_dim = edge_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self._beta = None

        self.att_l = Linear(self.in_dim, 1, bias=True)
        self.att_r = Linear(self.in_dim, 1, bias=True)
        self.att_edge = Linear(self.edge_dim, 1, bias=True)
        self.transform = Linear(self.in_dim * 2 + self.edge_dim, self.out_dim, bias=True)

        self.reset_parameters()

    def reset_parameters(self):
        self.att_l.reset_parameters()
        self.att_r.reset_parameters()
        self.att_edge.reset_parameters()
        self.transform.reset_parameters()
        self._cached_edge_index = None
        self._cached_adj_t = None

    def forward(self, node_feat: Tensor, edge_index: Adj, edge_feat: Tensor, return_attention_weights=None):
        alpha_l = self.att_l(node_feat)
        beta_e = self.att_edge(edge_feat)
        alpha_r = self.att_r(node_feat)

        # Debugging information
        #print(f"node_feat size: {node_feat.size()}")
        #print(f"edge_index size: {edge_index.size()}")
        #print(f"edge_feat size: {edge_feat.size()}")
        #print(f"alpha_l size: {alpha_l.size()}")
        #print(f"beta_e size: {beta_e.size()}")
        #print(f"alpha_r size: {alpha_r.size()}")

        row, col = edge_index
        deg = degree(col, node_feat.size(0), dtype=node_feat.dtype)
        deg_inv = deg.pow(-1)
        norm = deg_inv[col]

        out = self.propagate(edge_index, nodefeat=node_feat, edgefeat=edge_feat, alpha=(alpha_l, alpha_r), beta_e=beta_e,
                             edge_weight=norm, size=None)

        beta = self._beta
        final_out = self.transform(out)
        self._beta = None
        return final_out

    def message(self, nodefeat_j: Tensor, nodefeat_i: Tensor, edgefeat: Tensor, alpha_j: Tensor, alpha_i: Tensor, beta_e: Tensor,
                edge_weight: OptTensor) -> Tensor:
        assert edge_weight is not None
        beta_n = alpha_j - alpha_i
        beta = (beta_n + beta_e).tanh().squeeze(-1)

        #alpha = (alpha_j - alpha_i).tanh().squeeze(-1)
        self._beta = beta
        nodefeat_new = torch.cat([nodefeat_j, nodefeat_i], dim=1)
        x_new = torch.cat([nodefeat_new, edgefeat], dim=1)
        return x_new * beta.view(-1, 1) * edge_weight.view(-1, 1)



class SubgraphSampler_TAONA(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads = -1):
        super(SubgraphSampler_TAONA, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(TaonaConv(in_channels, in_channels, hidden_channels))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(TaonaConv(hidden_channels, in_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(TaonaConv(hidden_channels, in_channels, out_channels))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
    def forward(self, x, adj_t, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index=adj_t, edge_feat=edge_attr)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index=adj_t, edge_feat=edge_attr)
        return x, edge_attr

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=-1):
        super(GCN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, adj_t, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, adj_t)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)
        return x, edge_attr


class GraphTransformer(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=-1):
        super(GraphTransformer, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(TransformerConv(in_channels=in_channels, out_channels=hidden_channels//num_heads, heads=num_heads, edge_dim=in_channels, dropout=dropout))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(TransformerConv(in_channels=hidden_channels, out_channels=hidden_channels//num_heads, heads=num_heads, edge_dim=in_channels, dropout=dropout,))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(TransformerConv(in_channels=hidden_channels, out_channels=out_channels//num_heads, heads=num_heads, edge_dim=in_channels, dropout=dropout,))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, adj_t, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index=adj_t, edge_attr=edge_attr)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index=adj_t, edge_attr=edge_attr)
        return x, edge_attr

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=4):
        super(GAT, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=num_heads, concat=False))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels, heads=num_heads, concat=False))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(GATConv(hidden_channels, out_channels, heads=num_heads, concat=False))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index=edge_index, edge_attr=edge_attr)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x,edge_index=edge_index, edge_attr=edge_attr)
        return x, edge_attr


load_gnn_model = {
    'gcn': GCN,
    'gat': GAT,
    'gt': GraphTransformer,
    'taona': SubgraphSampler_TAONA,
    'qag': QueryAwareGNN,
    'differentiable': DifferentiableNodeSampler_SubgraphSampler,
    'moe': MOEGNN,
}
