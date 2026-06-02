import json
import pandas as pd
import torch
from torch.utils.data import Dataset
import pickle  # Missing import
import os  # Missing import for path operations


PATH = 'dataset/expla_graphs'
HYPER_CACHE_ROOT = f'{PATH}/hypergraph_cache'


class ExplaGraphsDataset(Dataset):
    def __init__(self):
        super().__init__()

        self.text = pd.read_csv(f'{PATH}/train_dev.tsv', sep='\t')
        self.prompt = 'Question: Do argument 1 and argument 2 support or counter each other? Answer in one word in the form of \'support\' or \'counter\'.\n\nAnswer:'
        self.graph = None
        self.graph_type = 'Explanation Graph'
        #self.q_embs = torch.load(f'{PATH}/q_embs.pt')

        self.KNN = False

        if self.KNN:
            with open(f'{PATH}/query_knn.pk', 'rb') as f:
                self.knn_idx = pickle.load(f)
        
    def __len__(self):
        """Return the len of the dataset."""
        return len(self.text)

    def __getitem__(self, index):

        text = self.text.iloc[index]
        graph = torch.load(f'{PATH}/graphs/{index}.pt')
        question = f'Argument 1: {text.arg1}\nArgument 2: {text.arg2}\n{self.prompt}'
        nodes = pd.read_csv(f'{PATH}/nodes/{index}.csv')
        edges = pd.read_csv(f'{PATH}/edges/{index}.csv')
        desc = nodes.to_csv(index=False)+'\n'+edges.to_csv(index=False)
        q_embs = torch.load(f'{PATH}/query_embeds/{index}.pt')

        hyper_payload = self._maybe_load_hypergraph_cache(index)

        if self.KNN:
            knn_idx = self.knn_idx[index]
            knn_desc = ""
            for i_ in knn_idx[0:1]:
                text_ = self.text.iloc[i_]
                question_ = f'Argument 1: {text_.arg1}\nArgument 2: {text_.arg2}\n{self.prompt}'
                question_ = question_ + text_.label + "\n\n"
                nodes_ = pd.read_csv(f'{PATH}/nodes/{i_}.csv')
                edges_ = pd.read_csv(f'{PATH}/edges/{i_}.csv')
                desc_ = nodes_.to_csv(index=False) + '\n' + edges_.to_csv(index=False)
                desc_ = "Give text graph:\n" + desc_ + "\n" + question_
                knn_desc += desc_
            
            
            item = {
                'id': index,
                'label': text['label'],
                'desc': knn_desc + desc,
                'graph': graph,
                'question': question,
                'q_embs': q_embs,
            }
            if hyper_payload is not None:
                item.update(hyper_payload)
            return item
        
        else:
            item = {
                'id': index,
                'label': text['label'],
                'desc': desc,
                'graph': graph,
                'question': question,
                'q_embs': q_embs,
            }
            if hyper_payload is not None:
                item.update(hyper_payload)
            return item

    def _maybe_load_hypergraph_cache(self, index):
        """
        Optional: load hypergraph cache if present.
        Backward compatible: if cache missing/incomplete, returns None.
        """
        if not os.path.isdir(HYPER_CACHE_ROOT):
            return None

        hyperedges_path = f'{HYPER_CACHE_ROOT}/hyperedges/{index}.json'
        hyperedge_text_path = f'{HYPER_CACHE_ROOT}/hyperedge_text/{index}.json'
        node2hyperedge_path = f'{HYPER_CACHE_ROOT}/node2hyperedge/{index}.json'
        incidence_path = f'{HYPER_CACHE_ROOT}/incidence/{index}.pt'

        if not (os.path.exists(hyperedges_path) and os.path.exists(hyperedge_text_path) and os.path.exists(node2hyperedge_path) and os.path.exists(incidence_path)):
            return None

        try:
            with open(hyperedges_path, 'r', encoding='utf-8') as f:
                hyperedges = json.load(f)
            with open(hyperedge_text_path, 'r', encoding='utf-8') as f:
                hyperedge_text_raw = json.load(f)
            with open(node2hyperedge_path, 'r', encoding='utf-8') as f:
                node2hyperedge_raw = json.load(f)
            incidence = torch.load(incidence_path, weights_only=False)

            hyperedge_text = {int(k): str(v) for k, v in hyperedge_text_raw.items()}
            node2hyperedge = {int(k): [int(x) for x in v] for k, v in node2hyperedge_raw.items()}
        except Exception:
            return None

        return {
            'hyperedges': hyperedges,
            'hyperedge_text': hyperedge_text,
            'node2hyperedge': node2hyperedge,
            'incidence': incidence,
        }

    def get_idx_split(self):

        # Load the saved indices
        with open(f'{PATH}/split/train_indices.txt', 'r') as file:
            train_indices = [int(line.strip()) for line in file]

        with open(f'{PATH}/split/val_indices.txt', 'r') as file:
            val_indices = [int(line.strip()) for line in file]

        with open(f'{PATH}/split/test_indices.txt', 'r') as file:
            test_indices = [int(line.strip()) for line in file]

        return {'train': train_indices, 'val': val_indices, 'test': test_indices}


if __name__ == '__main__':
    dataset = ExplaGraphsDataset()

    print(dataset.prompt)

    data = dataset[0]
    for k, v in data.items():
        print(f'{k}: {v}')

    split_ids = dataset.get_idx_split()
    for k, v in split_ids.items():
        print(f'# {k}: {len(v)}')
