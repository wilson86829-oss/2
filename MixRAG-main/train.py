import os
import gc
from functools import partial
from tqdm import tqdm
import torch
import json
import pandas as pd

from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.config import parse_args_llama
from src.utils.ckpt import _save_checkpoint, _reload_best_model, experiment_tag
from src.utils.collate import collate_fn
from src.utils.seed import seed_everything, dataloader_worker_init_fn
from src.utils.lr_schedule import adjust_learning_rate

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


def _eval_only(args, dataset, idx_split):
    seed = args.seed
    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)
    worker_init = partial(dataloader_worker_init_fn, base_seed=seed)
    nw = getattr(args, "num_workers", 0)
    test_dataset = [dataset[i] for i in idx_split["test"]]
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        drop_last=False,
        pin_memory=True,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=nw,
        worker_init_fn=worker_init if nw > 0 else None,
    )
    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)
    model = _reload_best_model(model, args)
    model.eval()
    torch.cuda.empty_cache()
    os.makedirs(f"{args.output_dir}/{args.dataset}", exist_ok=True)
    tag = experiment_tag(args)
    path = (
        f"{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_"
        f"llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_"
        f"gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}{tag}_seed{seed}.csv"
    )
    print(f"path: {path}")
    progress_bar_test = tqdm(range(len(test_loader)))
    with open(path, "w") as f:
        for step, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch)
                df = pd.DataFrame(output)
                for _, row in df.iterrows():
                    f.write(json.dumps(dict(row)) + "\n")
            progress_bar_test.update(1)
    acc = eval_funcs[args.dataset](path)
    print(f"Test Acc {acc}")


def main(args):

    # Step 1: Set up wandb
    seed = args.seed
    seed_everything(seed=args.seed)
    print(args)

    dataset = load_dataset[args.dataset]()
    idx_split = dataset.get_idx_split()

    if getattr(args, "eval_only", False):
        _eval_only(args, dataset, idx_split)
        return

    # Step 2: Build Node Classification Dataset
    train_dataset = [dataset[i] for i in idx_split['train']]
    val_dataset = [dataset[i] for i in idx_split['val']]
    test_dataset = [dataset[i] for i in idx_split['test']]

    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)
    worker_init = partial(dataloader_worker_init_fn, base_seed=seed)
    nw = getattr(args, "num_workers", 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        drop_last=True,
        pin_memory=True,
        shuffle=True,
        collate_fn=collate_fn,
        generator=dl_generator,
        num_workers=nw,
        worker_init_fn=worker_init if nw > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        drop_last=False,
        pin_memory=True,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=nw,
        worker_init_fn=worker_init if nw > 0 else None,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        drop_last=False,
        pin_memory=True,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=nw,
        worker_init_fn=worker_init if nw > 0 else None,
    )

    # Step 3: Build Model
    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)

    # Step 4 Set Optimizer
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}, ],
        betas=(0.9, 0.95)
    )
    trainable_params, all_param = model.print_trainable_params()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}")

    # Step 5. Training
    max_train_batches = int(getattr(args, "max_train_batches", 0) or 0)
    per_epoch = len(train_loader)
    if max_train_batches > 0:
        num_training_steps = min(args.num_epochs * per_epoch, max_train_batches)
    else:
        num_training_steps = args.num_epochs * per_epoch
    progress_bar = tqdm(range(num_training_steps))
    best_val_loss = float('inf')
    best_epoch = 0
    global_train_batches = 0
    capped_training_done = False

    for epoch in range(args.num_epochs):

        model.train()
        epoch_loss, accum_loss = 0., 0.
        batches_this_epoch = 0

        for step, batch in enumerate(train_loader):

            optimizer.zero_grad()
            loss = model(batch)
            loss.backward()

            clip_grad_norm_(optimizer.param_groups[0]['params'], 0.1)

            if (step + 1) % args.grad_steps == 0:
                adjust_learning_rate(optimizer.param_groups[0], args.lr, step / len(train_loader) + epoch, args)

            optimizer.step()
            epoch_loss, accum_loss = epoch_loss + loss.item(), accum_loss + loss.item()

            if (step + 1) % args.grad_steps == 0:
                lr = optimizer.param_groups[0]["lr"]
                accum_loss = 0.

            progress_bar.update(1)
            batches_this_epoch += 1
            global_train_batches += 1
            if max_train_batches > 0 and global_train_batches >= max_train_batches:
                capped_training_done = True
                break

        denom = max(batches_this_epoch, 1)
        print(f"Epoch: {epoch}|{args.num_epochs}: Train Loss (Epoch Mean): {epoch_loss / denom}")

        val_loss = 0.
        eval_output = []
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                loss = model(batch)
                val_loss += loss.item()
            val_loss = val_loss/len(val_loader)
            print(f"Epoch: {epoch}|{args.num_epochs}: Val Loss: {val_loss}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(model, optimizer, epoch, args, is_best=True)
            best_epoch = epoch

        print(f'Epoch {epoch} Val Loss {val_loss} Best Val Loss {best_val_loss} Best Epoch {best_epoch}')

        if capped_training_done:
            print(f'Capped training stop after {global_train_batches} train batches (max_train_batches={max_train_batches}).')
            break

        if epoch - best_epoch >= args.patience:
            print(f'Early stop at epoch {epoch}')
            break

    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()

    # Step 5. Evaluating
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    tag = experiment_tag(args)
    path = f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}{tag}_seed{seed}.csv'
    print(f'path: {path}')

    model = _reload_best_model(model, args)
    model.eval()
    progress_bar_test = tqdm(range(len(test_loader)))
    with open(path, "w") as f:
        for step, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch)
                df = pd.DataFrame(output)
                for _, row in df.iterrows():
                    f.write(json.dumps(dict(row)) + "\n")
            progress_bar_test.update(1)

    # Step 6. Post-processing & compute metrics
    acc = eval_funcs[args.dataset](path)
    print(f'Test Acc {acc}')


if __name__ == "__main__":

    args = parse_args_llama()

    main(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()
