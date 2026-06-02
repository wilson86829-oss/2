import re
import os
import torch
import pandas as pd

from tqdm import tqdm
from torch_geometric.data.data import Data

from sklearn.decomposition import PCA


import sys
import os

# Your target directory (relative or absolute)
path_to_add = os.path.abspath("./")

# Add it to sys.path if it's not already included
if path_to_add not in sys.path:
    sys.path.append(path_to_add)
    

from src.dataset.preprocess.generate_split import generate_split
from src.utils.lm_modeling import load_model, load_text2embedding
from src.dataset.preprocess.hypergraph_builder import HypergraphBuilder, save_payload


model_name = 'sbert'
path = 'dataset/expla_graphs'
dataset = pd.read_csv(f'{path}/train_dev.tsv', sep='\t')


def textualize_graph(graph):
    triplets = re.findall(r'\((.*?)\)', graph)
    nodes = {}
    edges = []
    for tri in triplets:
        src, edeg_attr, dst = tri.split(';')
        src = src.lower().strip()
        dst = dst.lower().strip()
        if src not in nodes:
            nodes[src] = len(nodes)
        if dst not in nodes:
            nodes[dst] = len(nodes)
        edges.append({'src': nodes[src], 'edge_attr': edeg_attr.lower().strip(), 'dst': nodes[dst], })

    nodes = pd.DataFrame(nodes.items(), columns=['node_attr', 'node_id'])
    edges = pd.DataFrame(edges)
    return nodes, edges


def step_one():
    # generate textual graphs
    os.makedirs(f'{path}/nodes', exist_ok=True)
    os.makedirs(f'{path}/edges', exist_ok=True)

    for i, row in tqdm(dataset.iterrows(), total=len(dataset)):
        nodes, edges = textualize_graph(row['graph'])
        nodes.to_csv(f'{path}/nodes/{i}.csv', index=False, columns=['node_id', 'node_attr'])
        edges.to_csv(f'{path}/edges/{i}.csv', index=False, columns=['src', 'edge_attr', 'dst'])


def step_two():

    def _encode_graph():
        
        print('Encoding graphs...')
        os.makedirs(f'{path}/graphs', exist_ok=True)
        for i in tqdm(range(len(dataset))):
            nodes = pd.read_csv(f'{path}/nodes/{i}.csv')
            edges = pd.read_csv(f'{path}/edges/{i}.csv')
            x = text2embedding(model, tokenizer, device, nodes.node_attr.tolist())
            e = text2embedding(model, tokenizer, device, edges.edge_attr.tolist())
            edge_index = torch.LongTensor([edges.src, edges.dst])
            data = Data(x=x, edge_index=edge_index, edge_attr=e, num_nodes=len(nodes))
            torch.save(data, f'{path}/graphs/{i}.pt')

    model, tokenizer, device = load_model[model_name]()
    text2embedding = load_text2embedding[model_name]

    _encode_graph()

# add by Lihui
def addtional_step():
    # encode query
    # encode questions
    print('Encoding questions...')
    os.makedirs(f'{path}/query_embeds', exist_ok=True)
    model, tokenizer, device = load_model[model_name]()
    text2embedding = load_text2embedding[model_name]
    prompt = 'Question: Do argument 1 and argument 2 support or counter each other? Answer in one word in the form of \'support\' or \'counter\'.\n\nAnswer:'
    data = pd.read_csv(f'{path}/train_dev.tsv', sep='\t')
    
    data_list = []
    raw_embeddings = []
    for index in range(len(data)):
        text = data.iloc[index]
        q_ = f'Argument 1: {text.arg1}\nArgument 2: {text.arg2}\n{prompt}'
        q_embs = text2embedding(model, tokenizer, device, [q_])
        torch.save(q_embs, f'{path}/query_embeds/{index}.pt')
        
    #     raw_embeddings.append(q_embs)
    
    # # Stack and apply PCA
    # raw_embeddings = torch.stack(raw_embeddings).squeeze(1)  # shape: (N, D)
    # pca = PCA(n_components=128)  # you can adjust to desired dimension
    # reduced = torch.tensor(pca.fit_transform(raw_embeddings.cpu().numpy()), dtype=torch.float32)
    
    # data_list = [Data(x=emb.unsqueeze(0)) for emb in reduced]
    # torch.save(data_list, f'{path}/q_embs.pt')


def build_hypergraph_cache(force: bool = False, limit: int = -1):
    """
    Optional post-step: build hypergraph cache from nodes/edges CSV.

    Default is OFF; enable by setting:
      EXPLA_BUILD_HYPERGRAPH_CACHE=1
    """
    cache_root = f'{path}/hypergraph_cache'
    out_hyperedges = f'{cache_root}/hyperedges'
    out_hyperedge_text = f'{cache_root}/hyperedge_text'
    out_node2hyperedge = f'{cache_root}/node2hyperedge'
    out_incidence = f'{cache_root}/incidence'

    os.makedirs(out_hyperedges, exist_ok=True)
    os.makedirs(out_hyperedge_text, exist_ok=True)
    os.makedirs(out_node2hyperedge, exist_ok=True)
    os.makedirs(out_incidence, exist_ok=True)

    builder = HypergraphBuilder(top_k=int(os.environ.get('EXPLA_HYPER_TOPK', '5')))
    n = len(dataset) if limit is None or limit < 0 else min(len(dataset), int(limit))

    print(f'Building hypergraph cache for {n} samples...')
    for i in tqdm(range(n), desc='hypergraph_cache'):
        hyperedges_json = f'{out_hyperedges}/{i}.json'
        hyperedge_text_json = f'{out_hyperedge_text}/{i}.json'
        node2hyperedge_json = f'{out_node2hyperedge}/{i}.json'
        incidence_pt = f'{out_incidence}/{i}.pt'

        if (not force) and os.path.exists(hyperedges_json) and os.path.exists(incidence_pt):
            continue

        nodes_csv = f'{path}/nodes/{i}.csv'
        edges_csv = f'{path}/edges/{i}.csv'
        if not (os.path.exists(nodes_csv) and os.path.exists(edges_csv)):
            continue

        row = dataset.iloc[i]
        payload = builder.build_from_csv(
            nodes_csv,
            edges_csv,
            arg1=str(row.get('arg1', '')),
            arg2=str(row.get('arg2', '')),
        )
        save_payload(payload, hyperedges_json, hyperedge_text_json, node2hyperedge_json, incidence_pt)



if __name__ == '__main__':
    step_one()
    step_two()
    # generate_split(len(dataset), f'{path}/split')
    
    addtional_step()

    # Optional hypergraph cache generation (default OFF).
    if os.environ.get('EXPLA_BUILD_HYPERGRAPH_CACHE', '0') == '1':
        force = os.environ.get('EXPLA_HYPER_FORCE', '0') == '1'
        limit = int(os.environ.get('EXPLA_HYPER_LIMIT', '-1'))
        build_hypergraph_cache(force=force, limit=limit)
