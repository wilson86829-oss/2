import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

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
        mask_hard = torch.zeros_like(logits).scatter(0, topk_idx, 1.0)
        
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

class DifferentiableSubgraphSampler(nn.Module):
    """End-to-end differentiable subgraph sampler"""
    def __init__(self, node_feat_dim, query_dim, hidden_dim, k=10, temperature=0.1):
        super().__init__()
        self.k = k
        self.temperature = temperature
        
        # Node-query scoring network
        self.scorer = nn.Sequential(
            nn.Linear(node_feat_dim + query_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Lihui: For moe could extend to multihead
        
        # GNN encoder (simple GCN)
        # Lihui: this one should be changed to gnn in GRetriever
        self.gnn = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        
        # LLM projection (simulated)
        # Lihui: projection for GRetriever
        self.llm_proj = nn.Linear(hidden_dim, 512)

    def forward(self, graph, query):
        """
        Args:
            graph: DGLGraph with node features 'h' (N x D)
            query: Query embedding (Q_dim)
        Returns:
            graph_embed: Graph embedding (hidden_dim)
            subgraph_mask: Selected node mask (N)
        """
        # 1. Compute node scores
        node_feats = graph.ndata['h']
        # Lihui: this is query embedding
        expanded_query = query.unsqueeze(0).expand(node_feats.size(0), -1)
        scorer_input = torch.cat([node_feats, expanded_query], dim=-1)
        # Lihui: get score
        logits = self.scorer(scorer_input).squeeze(-1)  # [N]
        
        # 2. Differentiable top-k sampling
        subgraph_mask = DifferentiableTopK.apply(logits, self.k, self.temperature)
        
        # 3. Mask node features
        masked_feats = node_feats * subgraph_mask.unsqueeze(-1)  # [N, D]
        
        # 4. Mask adjacency matrix
        adj = graph.adjacency_matrix().to_dense()
        masked_adj = adj * subgraph_mask.unsqueeze(0) * subgraph_mask.unsqueeze(1)
        
        # 5. Run GNN on masked graph
        x = self.gnn[0](masked_feats)
        x = torch.matmul(masked_adj, x)  # Simple GCN propagation
        x = F.relu(x)
        x = self.gnn[1](x)
        
        # 6. Pool node embeddings (sum pooling)
        graph_embed = x.sum(dim=0)  # [hidden_dim]
        
        # 7. Project for LLM input (simulated)
        llm_input = self.llm_proj(graph_embed)
        
        return llm_input, subgraph_mask

# Example usage
if __name__ == "__main__":
    import dgl
    import numpy as np
    
    # Create synthetic graph
    num_nodes = 100
    node_dim = 32
    query_dim = 64
    hidden_dim = 128
    
    g = dgl.rand_graph(num_nodes, num_edges=500)
    g.ndata['h'] = torch.randn(num_nodes, node_dim)
    query = torch.randn(query_dim)
    
    # Initialize sampler
    sampler = DifferentiableSubgraphSampler(
        node_feat_dim=node_dim,
        query_dim=query_dim,
        hidden_dim=hidden_dim,
        k=15,
        temperature=0.5
    )
    
    # Forward pass
    llm_input, mask = sampler(g, query)
    
    print("LLM input shape:", llm_input.shape)
    print("Subgraph mask:", mask.sum().item(), "nodes selected")
    print("Mask gradient enabled:", mask.requires_grad)



######
class JointModel(nn.Module):
    def __init__(self, sampler, llm):
        super().__init__()
        self.sampler = sampler
        self.llm = llm  # Pretrained LLM with adapter

    def forward(self, graph, query, question):
        # Get subgraph representation
        graph_embed, _ = self.sampler(graph, query)
        
        # Prepare LLM input
        inputs = self.llm.prepare_inputs(
            question=question,
            graph_embed=graph_embed,
            textual_graph=graph_to_text(graph)  # Textualized subgraph
        )
        
        # Generate output
        return self.llm.generate(inputs)
    