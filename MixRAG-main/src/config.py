import argparse

def csv_list(string):
    return string.split(',')

def parse_args_llama():
    parser = argparse.ArgumentParser(description="G-Retriever")

    parser.add_argument("--model_name", type=str, default='graph_llm')
    parser.add_argument("--project", type=str, default="project_g_retriever")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--dataset", type=str, default='expla_graphs')
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--patience", type=float, default=2)

    # Model Training
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--grad_steps", type=int, default=2)

    # Learning Rate Scheduler
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=float, default=1)
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=0,
        help="If >0, stop after this many train DataLoader batches (total across epochs). 0 = no cap (full epochs). Val/test unchanged.",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip training/val; load checkpoint_best for this config tag+seed, run full test, write CSV, print Test Acc.",
    )

    # Inference
    parser.add_argument("--eval_batch_size", type=int, default=16)

    # LLM related
    parser.add_argument("--llm_model_name", type=str, default='7b')
    parser.add_argument("--llm_model_path", type=str, default='')
    parser.add_argument("--llm_frozen", type=str, default='True')
    parser.add_argument("--llm_num_virtual_tokens", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default='output')
    parser.add_argument("--max_txt_len", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--max_memory", type=csv_list, default=[80,80])

    parser.add_argument("--gnn_model_name", type=str, default='moe')

    parser.add_argument("--gnn_num_layers", type=int, default=4)
    parser.add_argument("--gnn_in_dim", type=int, default=1024)
    parser.add_argument("--gnn_hidden_dim", type=int, default=1024)
    parser.add_argument("--gnn_num_heads", type=int, default=4)
    parser.add_argument("--gnn_dropout", type=float, default=0.0)
    parser.add_argument("--gnn_k", type=int, default=100)
    parser.add_argument(
        "--hypermixrag_preset",
        type=str,
        default="baseline",
        choices=["baseline", "paper_track"],
        help="baseline: do not pass hyperedges into MOE expert2; paper_track: pass cached hyperedges into expert2.",
    )
    parser.add_argument(
        "--moe_expert_only",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="0=full MOE mix; 1/2/3=use only that expert output (gate unused).",
    )
    parser.add_argument(
        "--moe_disable_expert3",
        type=int,
        default=0,
        choices=[0, 1],
        help="1=full MOE mode only: skip expert3 (full-graph TAONA) forward; mix expert1+expert2 with gate weights renormalized over dims 0–1. Ignored when moe_expert_only!=0.",
    )
    parser.add_argument(
        "--moe_disable_expert1",
        type=int,
        default=0,
        choices=[0, 1],
        help="1=full MOE mode only: skip expert1 (query-conditioned subgraph sampler) forward; mix expert2+expert3 with gate dims 1–2 renormalized. Cannot combine with moe_disable_expert3=1. Ignored when moe_expert_only!=0.",
    )
    parser.add_argument(
        "--run_artifact_suffix",
        type=str,
        default="",
        help="Optional tag appended to checkpoint/CSV filenames only (same training if other args match).",
    )
    parser.add_argument(
        "--expert2_repair_mode",
        type=str,
        default="none",
        choices=["none", "e2_residual_blend", "e2_low_align_fallback"],
        help="Expert2-only optional repair: none=paper_track/baseline behavior unchanged; "
        "e2_residual_blend=mix hyperedge GNN out with baseline edge-sampler path; "
        "e2_low_align_fallback=more baseline when alignment hits/mask mass are low.",
    )
    parser.add_argument(
        "--expert2_residual_beta",
        type=float,
        default=0.22,
        help="e2_residual_blend: weight on baseline path (hyper weight = 1 - beta).",
    )
    parser.add_argument(
        "--expert2_fallback_h_ref",
        type=float,
        default=8.0,
        help="e2_low_align_fallback: reference scale for alignment hit count.",
    )
    parser.add_argument(
        "--expert2_fallback_m_ref",
        type=float,
        default=8.0,
        help="e2_low_align_fallback: reference scale for hyperedge mask sum.",
    )
    parser.add_argument(
        "--expert2_fallback_max_beta",
        type=float,
        default=0.38,
        help="e2_low_align_fallback: max baseline weight when alignment is weakest.",
    )
    parser.add_argument(
        "--expert2_fallback_d_ref",
        type=float,
        default=8.0,
        help="e2_low_align_fallback + relation_aware: reference scale for relation disambiguation count in trust t.",
    )
    parser.add_argument(
        "--expert2_hyperedge_match_mode",
        type=str,
        default="topology",
        choices=["topology", "relation_aware"],
        help="Expert2 hyperedge alignment: topology=(src,dst) only; relation_aware=use edge_attr vs graph.edge_relation when present.",
    )

    args = parser.parse_args()
    return args
