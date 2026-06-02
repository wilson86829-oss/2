#!/usr/bin/env python3
"""
Expert2-only fast screening: smoke (few train batches) and proxy (val-only, no test).
  Proxy can cap train steps via --proxy_max_train_batches for ultra-short seed-3 canary runs.

Does not change training math; uses the same dataloader/model stack as train.py.
Run from repo root:  cd MixRAG-main && python scripts/expert2_fast_screen.py ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from types import SimpleNamespace

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

# Repo root = parent of scripts/
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.config import parse_args_llama  # noqa: E402
from src.dataset import load_dataset  # noqa: E402
from src.model import load_model, llama_model_path  # noqa: E402
from src.utils.collate import collate_fn  # noqa: E402
from src.utils.lr_schedule import adjust_learning_rate  # noqa: E402
from src.utils.seed import dataloader_worker_init_fn, seed_everything  # noqa: E402


def _default_train_args() -> SimpleNamespace:
    """Mirror train.py + parse_args_llama defaults without argv side effects."""
    argv_bak = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        a = parse_args_llama()
    finally:
        sys.argv = argv_bak
    return a


def _build_loaders(args, seed: int):
    dataset = load_dataset[args.dataset]()
    idx_split = dataset.get_idx_split()
    train_dataset = [dataset[i] for i in idx_split["train"]]
    val_dataset = [dataset[i] for i in idx_split["val"]]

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
    return train_loader, val_loader, dataset


def _load_graph_llm(args):
    args.llm_model_path = llama_model_path[args.llm_model_name]
    dataset = load_dataset[args.dataset]()
    return load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)


def run_smoke(args, candidate_id: str, num_batches: int) -> dict:
    seed_everything(seed=args.seed)
    train_loader, _, _ = _build_loaders(args, args.seed)
    model = _load_graph_llm(args)
    expert2 = model.graph_encoder.expert2
    expert2_batch_stats: list[dict] = []

    def forward_hook(_module, _inp, out):
        out_tensor, edge_mask = out
        expert2_batch_stats.append(
            {
                "expert2_out_norm": float(out_tensor.detach().float().norm().item()),
                "expert2_out_all_finite": bool(torch.isfinite(out_tensor).all().item()),
                "hyperedge_alignment_hits": int(getattr(expert2, "_last_hyperedge_alignment_hits", 0)),
                "edge_mask_sum": float(edge_mask.detach().sum().item()) if edge_mask is not None else None,
                "hyperedge_relation_attr_uses": int(getattr(expert2, "_last_hyperedge_relation_attr_uses", 0)),
                "hyperedge_relation_disambiguations": int(
                    getattr(expert2, "_last_hyperedge_relation_disambiguations", 0)
                ),
            }
        )

    h = expert2.register_forward_hook(forward_hook)
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": args.lr, "weight_decay": args.wd}],
        betas=(0.9, 0.95),
    )

    model.train()
    losses = []
    nan_inf_flags = []
    backward_ok = True
    forward_ok = True

    try:
        for step, batch in enumerate(train_loader):
            if step >= num_batches:
                break
            optimizer.zero_grad()
            try:
                loss = model(batch)
            except Exception as e:
                forward_ok = False
                return {
                    "candidate_id": candidate_id,
                    "ok": False,
                    "forward_ok": False,
                    "backward_ok": False,
                    "error": f"forward: {e!r}",
                }

            li = float(loss.item())
            losses.append(li)
            nan_inf_flags.append(not (torch.isfinite(loss).item()))

            try:
                loss.backward()
                clip_grad_norm_(optimizer.param_groups[0]["params"], 0.1)
                if (step + 1) % args.grad_steps == 0:
                    adjust_learning_rate(
                        optimizer.param_groups[0],
                        args.lr,
                        step / len(train_loader) + 0,
                        args,
                    )
                optimizer.step()
            except Exception as e:
                backward_ok = False
                return {
                    "candidate_id": candidate_id,
                    "ok": False,
                    "forward_ok": forward_ok,
                    "backward_ok": False,
                    "losses": losses,
                    "error": f"backward: {e!r}",
                }

    finally:
        try:
            h.remove()
        except Exception:
            pass

    loss_decreased = len(losses) >= 2 and losses[1] < losses[0]
    return {
        "candidate_id": candidate_id,
        "ok": forward_ok and backward_ok and not any(nan_inf_flags),
        "forward_ok": forward_ok,
        "backward_ok": backward_ok,
        "nan_or_inf_in_loss": any(nan_inf_flags),
        "losses_per_batch": losses,
        "loss_decreased_batch1_to_batch2": loss_decreased,
        "expert2_hook_stats_per_batch": expert2_batch_stats,
    }


def run_proxy(
    args,
    candidate_id: str,
    max_train_batches: int = 0,
    max_val_batches: int = 0,
) -> dict:
    """
    Validation only in output; no test CSV.
    If max_train_batches > 0: train exactly that many steps (epoch 0 LR schedule), then val.
    Else: same as train.py for args.num_epochs full passes over train_loader.
    If max_val_batches > 0: average loss over first N val batches only (faster ranking).
    """
    seed_everything(seed=args.seed)
    train_loader, val_loader, _ = _build_loaders(args, args.seed)
    model = _load_graph_llm(args)
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": args.lr, "weight_decay": args.wd}],
        betas=(0.9, 0.95),
    )

    train_batches_done = 0
    train_loss_sum = 0.0
    val_batches_used = 0

    if max_train_batches and max_train_batches > 0:
        total = max_train_batches
        progress_bar = tqdm(range(total), desc=f"proxy {candidate_id} seed{args.seed} cap={max_train_batches}")
        model.train()
        for step, batch in enumerate(train_loader):
            if step >= max_train_batches:
                break
            optimizer.zero_grad()
            loss = model(batch)
            loss.backward()
            clip_grad_norm_(optimizer.param_groups[0]["params"], 0.1)
            if (step + 1) % args.grad_steps == 0:
                adjust_learning_rate(
                    optimizer.param_groups[0],
                    args.lr,
                    step / len(train_loader) + 0,
                    args,
                )
            optimizer.step()
            train_loss_sum += loss.item()
            train_batches_done += 1
            progress_bar.update(1)
        progress_bar.close()
        train_mean = train_loss_sum / max(train_batches_done, 1)
        budget_note = f"train_capped_{max_train_batches}_batches"
        num_epochs_effective = 0
        val_loss_acc = 0.0
        val_batches_used = 0
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                if max_val_batches and step >= max_val_batches:
                    break
                val_loss_acc += model(batch).item()
                val_batches_used += 1
        val_mean = val_loss_acc / max(val_batches_used, 1)
    else:
        num_training_steps = args.num_epochs * len(train_loader)
        progress_bar = tqdm(range(num_training_steps), desc=f"proxy {candidate_id} seed{args.seed}")
        train_mean = 0.0
        val_mean = 0.0
        for epoch in range(args.num_epochs):
            model.train()
            epoch_loss = 0.0
            for step, batch in enumerate(train_loader):
                optimizer.zero_grad()
                loss = model(batch)
                loss.backward()
                clip_grad_norm_(optimizer.param_groups[0]["params"], 0.1)
                if (step + 1) % args.grad_steps == 0:
                    adjust_learning_rate(
                        optimizer.param_groups[0],
                        args.lr,
                        step / len(train_loader) + epoch,
                        args,
                    )
                optimizer.step()
                epoch_loss += loss.item()
                progress_bar.update(1)
            train_mean = epoch_loss / max(len(train_loader), 1)
            train_batches_done = len(train_loader)
            val_loss_acc = 0.0
            model.eval()
            val_batches_used = 0
            with torch.no_grad():
                for step, batch in enumerate(val_loader):
                    if max_val_batches and step >= max_val_batches:
                        break
                    val_loss_acc += model(batch).item()
                    val_batches_used += 1
            val_mean = val_loss_acc / max(val_batches_used, 1)
        progress_bar.close()
        budget_note = f"full_epochs_{args.num_epochs}"
        num_epochs_effective = args.num_epochs

    return {
        "candidate_id": candidate_id,
        "seed": args.seed,
        "num_epochs_requested": args.num_epochs,
        "num_epochs_effective": num_epochs_effective,
        "proxy_max_train_batches": max_train_batches,
        "train_batches_completed": train_batches_done,
        "proxy_max_val_batches": max_val_batches,
        "val_batches_used": val_batches_used,
        "train_budget": budget_note,
        "train_loss_mean_over_completed_batches": train_mean,
        "val_loss_mean": val_mean,
        "note": "proxy only — not a final benchmark; compare candidates at the same train/val batch caps",
    }


def main():
    p = argparse.ArgumentParser(description="Expert2 fast screen (smoke / proxy)")
    p.add_argument("--mode", choices=["smoke", "proxy"], required=True)
    p.add_argument("--candidate_id", type=str, default="paper_track_moe_full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke_batches", type=int, default=2)
    p.add_argument("--num_epochs", type=int, default=1, help="proxy: full epochs (ignored if proxy_max_train_batches>0)")
    p.add_argument(
        "--proxy_max_train_batches",
        type=int,
        default=0,
        help="proxy: stop after N train batches (0 = use num_epochs full passes). Prefer for seed-3 canary.",
    )
    p.add_argument(
        "--proxy_max_val_batches",
        type=int,
        default=0,
        help="proxy: use first N val batches only for mean val loss (0 = full val set).",
    )
    p.add_argument("--output_json", type=str, default="", help="write result JSON to this path")
    # Pass-through overrides (same CLI as train.py where needed)
    p.add_argument("--dataset", type=str, default="expla_graphs")
    p.add_argument("--batch_size", type=int, default=5)
    p.add_argument("--gnn_k", type=int, default=2)
    p.add_argument("--hypermixrag_preset", type=str, default="paper_track", choices=["baseline", "paper_track"])
    p.add_argument("--moe_expert_only", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--llm_model_name", type=str, default="7b")
    p.add_argument("--llm_frozen", type=str, default="True")
    p.add_argument("--model_name", type=str, default="graph_llm")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--grad_steps", type=int, default=2)
    p.add_argument("--gnn_model_name", type=str, default="moe")
    p.add_argument("--gnn_num_layers", type=int, default=4)
    p.add_argument("--gnn_in_dim", type=int, default=1024)
    p.add_argument("--gnn_hidden_dim", type=int, default=1024)
    p.add_argument("--gnn_num_heads", type=int, default=4)
    p.add_argument("--gnn_dropout", type=float, default=0.0)
    p.add_argument("--max_txt_len", type=int, default=512)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--max_memory", type=str, default="80,80")
    p.add_argument(
        "--expert2_repair_mode",
        type=str,
        default="none",
        choices=["none", "e2_residual_blend", "e2_low_align_fallback"],
    )
    p.add_argument("--expert2_residual_beta", type=float, default=0.22)
    p.add_argument("--expert2_fallback_h_ref", type=float, default=8.0)
    p.add_argument("--expert2_fallback_m_ref", type=float, default=8.0)
    p.add_argument("--expert2_fallback_max_beta", type=float, default=0.38)
    p.add_argument("--expert2_fallback_d_ref", type=float, default=8.0)
    p.add_argument(
        "--expert2_hyperedge_match_mode",
        type=str,
        default="topology",
        choices=["topology", "relation_aware"],
    )
    cli = p.parse_args()

    base = _default_train_args()
    for k in (
        "dataset",
        "batch_size",
        "gnn_k",
        "hypermixrag_preset",
        "moe_expert_only",
        "llm_model_name",
        "llm_frozen",
        "model_name",
        "lr",
        "wd",
        "grad_steps",
        "gnn_model_name",
        "gnn_num_layers",
        "gnn_in_dim",
        "gnn_hidden_dim",
        "gnn_num_heads",
        "gnn_dropout",
        "max_txt_len",
        "max_new_tokens",
        "num_epochs",
        "expert2_repair_mode",
        "expert2_residual_beta",
        "expert2_fallback_h_ref",
        "expert2_fallback_m_ref",
        "expert2_fallback_max_beta",
        "expert2_fallback_d_ref",
        "expert2_hyperedge_match_mode",
    ):
        setattr(base, k, getattr(cli, k))
    base.max_memory = cli.max_memory.split(",")
    base.seed = cli.seed

    os.chdir(_REPO_ROOT)
    if cli.mode == "smoke":
        out = run_smoke(base, cli.candidate_id, cli.smoke_batches)
    else:
        out = run_proxy(
            base,
            cli.candidate_id,
            max_train_batches=cli.proxy_max_train_batches,
            max_val_batches=cli.proxy_max_val_batches,
        )

    print(json.dumps(out, indent=2))
    if cli.output_json:
        os.makedirs(os.path.dirname(cli.output_json) or ".", exist_ok=True)
        with open(cli.output_json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
