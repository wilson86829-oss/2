from torch_geometric.data import Batch
import torch


def collate_fn(original_batch):
    batch = {}
    all_keys = set()
    for d in original_batch:
        all_keys.update(d.keys())

    for k in all_keys:
        # Keep backward compatibility: for required keys, every sample has it.
        # For optional hypergraph keys, some samples may not have it; we fill None.
        batch[k] = [d.get(k, None) for d in original_batch]

    if 'graph' in batch and all(g is not None for g in batch['graph']):
        batch['graph'] = Batch.from_data_list(batch['graph'])
    if 'image' in batch and all(img is not None for img in batch['image']):
        batch['image'] = Batch.from_data_list(batch['image'])
    if 'q_embs' in batch and all(q is not None for q in batch['q_embs']):
        batch['q_embs'] = torch.stack(batch['q_embs'], dim=0)

    if 'incidence' in batch and all(x is not None for x in batch['incidence']):
        # incidence is optional and can have variable shapes; stack only when safe.
        try:
            if all(torch.is_tensor(x) for x in batch['incidence']):
                shapes = [tuple(x.shape) for x in batch['incidence']]
                if len(set(shapes)) == 1:
                    batch['incidence'] = torch.stack(batch['incidence'], dim=0)
        except Exception:
            pass
    return batch
