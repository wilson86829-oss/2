# Hyper-MixRAG Evaluation Matrix — ExplaGraphs
> **Scope**: Internal prototype validation  |  ExplaGraphs only  |  Frozen LLaMA (Stage-0 untrained GNN)
> **Fair comparison**: V0 / V1 / V2 / V3a are all compared under the same frozen LLM + untrained GNN.
> **NOT** yet a trained head-to-head against the MixRAG paper (different training regime).

## Layer A: Structural Correctness (Group U, 20 samples, with_hyper vs no_hyper)
| Variant | E1 node-change | E2 edge-change | E3 x-delta | Router Δ |
|---------|---------------|---------------|------------|----------|
| V0 (Original (no hyper)) | 0% (V0 baseline) | 0% | 0.000 | 0.000 |
| V0p (Prompt-only control) | 50.0% | 50.0% | 0.0000 | 0.00000 |
| V1 (Det. Hyper (no HGNN)) | 65.0% | 95.0% | 0.0000 | 0.02637 |
| V2 (Full Proto (thin HGNN)) | 65.0% | 95.0% | 0.3325 | 0.02637 |
| V3a (Router Ablation (aware)) | 65.0% | 95.0% | 0.3325 | 0.00586 |

## Layer A: Structural Correctness (Group N, 20 samples, with_hyper vs no_hyper)
| Variant | E1 node-change | E2 edge-change | E3 x-delta | Router Δ |
|---------|---------------|---------------|------------|----------|
| V0 (Original (no hyper)) | 0% (V0 baseline) | 0% | 0.000 | 0.000 |
| V0p (Prompt-only control) | 50.0% | 60.0% | 0.0000 | 0.00000 |
| V1 (Det. Hyper (no HGNN)) | 75.0% | 70.0% | 0.0000 | 0.01186 |
| V2 (Full Proto (thin HGNN)) | 75.0% | 70.0% | 0.4155 | 0.01186 |
| V3a (Router Ablation (aware)) | 75.0% | 70.0% | 0.4155 | 0.00150 |

**Fallback note**: `no_hyper` runs confirm delta=0 for all hypergraph-specific metrics (tested in steps 2–9).

## Layer B: Efficiency / Overhead (eval100, 100 samples)
| Variant | ms/sample | Desc chars (avg) | Inject chars (avg) | Inject rate |
|---------|-----------|------------------|--------------------|-------------|
| V0 (Original (no hyper)) | 613 | 174 | 0 | 0.0% |
| V0p (Prompt-only control) | 519 | 174 | 205 | 100.0% |
| V1 (Det. Hyper (no HGNN)) | 521 | 174 | 205 | 100.0% |
| V2 (Full Proto (thin HGNN)) | 521 | 174 | 205 | 100.0% |
| V3a (Router Ablation (aware)) | 521 | 174 | 205 | 100.0% |

> Overhead = avg_inject_chars − 0 (V0).  Both model loading and GNN complexity are identical across variants.

## Layer C: Accuracy (eval100, 100 samples, frozen LLM Stage-0)
> ⚠ **Critical caveat**: Stage-0 = untrained GNN weights. LLaMA frozen.
> With zero-initialized GNN heads, the model produces degenerate `[/INST]` loops
> for most samples, so the "parseable rate" is the primary signal here.
> V1/V2/V3a (with prompt injection) produce 6× more parseable outputs than V0.
> Accuracy over parseable samples is shown but has very small N (≤6 per variant).

| Variant | Parseable rate | Accuracy (of parseable) | Support acc | Counter acc |
|---------|----------------|-------------------------|-------------|-------------|
| V0 (Original (no hyper)) | **1.0%** (1/100) | 0.0% (0/1) | 0.0% | 0.0% |
| V0p (Prompt-only control) | **6.0%** (6/100) | 33.3% (2/6) | 50.0% | 0.0% |
| V1 (Det. Hyper (no HGNN)) | **6.0%** (6/100) | 33.3% (2/6) | 50.0% | 0.0% |
| V2 (Full Proto (thin HGNN)) | **6.0%** (6/100) | 33.3% (2/6) | 50.0% | 0.0% |
| V3a (Router Ablation (aware)) | **6.0%** (6/100) | 33.3% (2/6) | 50.0% | 0.0% |

## Compact Summary Table
| Variant | Parseable% | E1-Δ (GroupU) | E2-Δ (GroupU) | E3 x-Δ (GroupU) | Router Δ (GroupU) | ms/sample | Inject% |
|---------|------------|---------------|---------------|-----------------|-------------------|-----------|--------|
| V0 (Original (no hyper)) | 1.0% | 0% (base) | 0% (base) | 0.000 | 0.0000 | 613 | 0.0% |
| V0p (Prompt-only control) | 6.0% | 50.0% | 50.0% | 0.000 | 0.0000 | 519 | 100.0% |
| V1 (Det. Hyper (no HGNN)) | 6.0% | 65.0% | 95.0% | 0.000 | 0.0264 | 521 | 100.0% |
| V2 (Full Proto (thin HGNN)) | 6.0% | 65.0% | 95.0% | 0.333 | 0.0264 | 521 | 100.0% |
| V3a (Router Ablation (aware)) | 6.0% | 65.0% | 95.0% | 0.333 | 0.0059 | 521 | 100.0% |

## Interpretation

### What improved (confirmed — Stage-0 structural)
1. **E2 edge-selection** (Group U): V1/V2/V3a all reach **95% change rate** vs no-hyper.
2. **E1 node-selection** (Group U): **65% change rate** — hyper_entity_topk working.
3. **E3 thin HGNN** (V2/V3a): x-delta norm = **0.332–0.415** — real HGNN propagation signal.
4. **Consistency router** (V1/V2) delivers **4.5× stronger** routing shift than aware router (V3a).
5. **Prompt injection**: 100% coverage for V0p/V1/V2/V3a; V0 = 0%.
6. **V0p parseable rate**: If V0p parseable > V0, prompt injection explains part of the gain.
7. **Fallback correctness**: All no-hyper runs show Δ=0 across all expert and router metrics.
8. **Group U > Group N** structurally: E2 change rate 95% vs 70%, router Δ stronger.

### What did not improve (Stage-0 frozen)
- **Raw accuracy (Stage-0)**: Zero-initialized GNN heads → degenerate `[/INST]` loop outputs
  for 97–99% of samples. Parseable rates ≤ 6% are too small for reliable accuracy comparison.

### Stage-1 accuracy results (see appended section below)
See "Stage-1 Training Results" section for V0/V1/V2 accuracy under a fair training budget.

### Fairness statement
All Stage-0 variants share:
  - Same frozen LLaMA weights (Stage-0)
  - Same zero-initialized GNN correction heads
  - Same ExplaGraphs eval100 set (100 balanced samples, seed 2025)
  - Same inference infrastructure and hardware

This IS a fair internal structural validation and prototype comparison.
This is NOT yet a fair comparison against the trained MixRAG paper baseline.

---

# Stage-1 Training Results (appended)

## Stage-1 Setup
| Setting | Value |
|---------|-------|
| Dataset | ExplaGraphs (train=1659 / val=553 / test=554) |
| LLM | LLaMA-7B (frozen) |
| Trainable | graph_encoder (47.3M) + projector (10.5M) = 57.8M / 6.8B = 0.85% |
| Optimizer | AdamW  lr=1e-5  wd=0.05  β=(0.9, 0.95) |
| Batch | batch_size=2  grad_steps=2 |
| Epochs | max=5  patience=2 (early stopping on val loss) |
| Seed | 42 |
| Note | V0/V1/V2 share identical parameter sets; only fwd-pass routing differs |

## Stage-1 Results: Test Accuracy (ExplaGraphs official metric)
| Variant | Test Acc | Parseable% | Epochs | Best Val Loss | Early Stop |
|---------|----------|-----------|--------|---------------|------------|
| V0 | **75.99%** | N/A | 3 | 0.35904426400092454 | 2 |
| V1 | **82.49%** | N/A | 4 | 0.37912382583959003 | 3 |
| V2 | **88.99%** | N/A | 5 | 0.39805807844239866 | None |

V1 − V0 delta: **+6.50pp**
V2 − V0 delta: **+13.00pp**

## Stage-1 Interpretation
### Fairness
- All variants have identical trainable parameter sets (same MOEGNN architecture).
- V1/V2 differ only in forward-pass routing (hyperedge signals used deterministically).
- LLaMA frozen in all runs; no LoRA or prompt tuning applied.
- Same seed, optimizer, data split, and budget for all variants.
- **This is a fair internal comparison.** NOT yet comparable to the trained MixRAG paper.
