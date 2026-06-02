scene_graphs two-arm E2E train (baseline vs locked hyper) — status
==================================================================

Phase 0 (hard-case gate): PASSED (see preflight_gate_*.json in parent dir).

Full train.py cost note
-----------------------
With batch_size=4, len(train_loader)=14994 steps/epoch, ~1.0–1.1 s/step on this
stack → ~4.2–4.6 h per epoch. Default num_epochs=10 with patience=2 still
implies multi-epoch runs → tens of GPU-hours per seed per arm.

Sequential driver script (MixRAG-main):
  bash scripts/run_scene_graphs_e2e_two_arm.sh
Env override:
  OUT_ROOT=/path/to/dir bash scripts/run_scene_graphs_e2e_two_arm.sh

After each run: grep 'Test Acc' train_*.log ; grep 'Early stop' train_*.log
Best epoch: grep 'Best Epoch' train_*.log

Checkpoint pattern:
  ${OUT_ROOT}/scene_graphs/model_name_graph_llm_*_hypermixrag_<preset>_..._seed<N>_checkpoint_best.pth

Optional disk recovery (keep CSV + logs):
  rm -f <path-to>_checkpoint_best.pth

Seed 2 jobs are commented in the shell script; uncomment after Phase-3 decision.
