# Hyper-MixRAG-v0 Case Studies

Five representative Group U samples showing the combined effect of
`deterministic_hyper_rerank` (expert2 edge selection) and
`append_top_hyperedges` (prompt-side evidence injection).

**Selection rule**: lowest Jaccard (maximum reranking disruption), mix of labels.
**No model retraining.** All changes are deterministic from the hyperedge cache.

---

## Case 1 — Sample ID 58

**Label**: `support` · **Edges**: 8 · **Hyperedges**: 5 · **Jaccard**: 0.33

### Question
> Argument 1: Autonomous cars should be banned because glitches may cause them to malfunction, which is very dangerous considering that human lives are being transported.  
> Argument 2: There have been computer glitches in the past that caused global problems after a simple glitch in an update.

### Edge Selection Comparison

| | Baseline (no-hyper) | Hyper-reranked |
|--|---------------------|----------------|
| Selected edges | [0, 6] | [6, 7] |
| Jaccard overlap | — | 0.33 |

**Dropped by reranking** (baseline only):
- Edge 0: *programming error* --[synonym of]--> *malfunction*

**Promoted by hyperedge reranking** (hyper only):
- Edge 7: *simple glitch* --[is a]--> *dangerous*

### Evidence Chains Injected into Prompt

```
Evidence chains:
• autonomous cars --[capable of]--> programming error --[synonym of]--> malfunction --[causes]--> global problems  [score:11,both]
• malfunction --[causes]--> global problems --[created by]--> simple glitch --[is a]--> dangerous  [score:10,both]
```

### Full Edge Table

| idx | Source | Relation | Target | Role |
|-----|--------|----------|--------|------|
| 0 | programming error | synonym of | malfunction | ✓ baseline only |
| 1 | dangerous | desires | no autonomous cars |  |
| 2 | malfunction | causes | global problems |  |
| 3 | global problems | created by | simple glitch |  |
| 4 | autonomous cars | made of | automated computer systems |  |
| 5 | automated computer systems | has subevent | simple glitch |  |
| 6 | autonomous cars | capable of | programming error | ✓ both |
| 7 | simple glitch | is a | dangerous | ⬆ hyper-promoted |

---

## Case 2 — Sample ID 615

**Label**: `support` · **Edges**: 8 · **Hyperedges**: 5 · **Jaccard**: 0.00

### Question
> Argument 1: If we deny horrific events like the holocaust, it is hard to prevent them from happening again, because we learn from past mistakes  
> Argument 2: History is filled with lessons

### Edge Selection Comparison

| | Baseline (no-hyper) | Hyper-reranked |
|--|---------------------|----------------|
| Selected edges | [0, 3] | [4, 5] |
| Jaccard overlap | — | 0.00 |

**Dropped by reranking** (baseline only):
- Edge 0: *history* --[has subevent]--> *lessons*
- Edge 3: *past mistakes* --[has context]--> *war and strife*

**Promoted by hyperedge reranking** (hyper only):
- Edge 4: *war and strife* --[at location]--> *holocaust*
- Edge 5: *holocaust* --[has context]--> *genocide*

### Evidence Chains Injected into Prompt

```
Evidence chains:
• history --[has context]--> past mistakes --[has context]--> war and strife --[at location]--> holocaust  [score:11,both]
• lessons --[created by]--> past mistakes --[has context]--> war and strife --[at location]--> holocaust  [score:11,both]
```

### Full Edge Table

| idx | Source | Relation | Target | Role |
|-----|--------|----------|--------|------|
| 0 | history | has subevent | lessons | ✓ baseline only |
| 1 | lessons | created by | past mistakes |  |
| 2 | history | has context | past mistakes |  |
| 3 | past mistakes | has context | war and strife | ✓ baseline only |
| 4 | war and strife | at location | holocaust | ⬆ hyper-promoted |
| 5 | holocaust | has context | genocide | ⬆ hyper-promoted |
| 6 | genocide | is a | significant world event |  |
| 7 | significant world event | not capable of | deny |  |

---

## Case 3 — Sample ID 854

**Label**: `support` · **Edges**: 8 · **Hyperedges**: 5 · **Jaccard**: 0.00

### Question
> Argument 1: private military companies should not be banned.  
> Argument 2: Private military companies increase competition.

### Edge Selection Comparison

| | Baseline (no-hyper) | Hyper-reranked |
|--|---------------------|----------------|
| Selected edges | [1, 5] | [2, 7] |
| Jaccard overlap | — | 0.00 |

**Dropped by reranking** (baseline only):
- Edge 1: *advancement* --[not desires]--> *banned*
- Edge 5: *fewer regulations* --[not created by]--> *government*

**Promoted by hyperedge reranking** (hyper only):
- Edge 2: *government* --[not causes]--> *advancement*
- Edge 7: *private military companies* --[causes]--> *advancement*

### Evidence Chains Injected into Prompt

```
Evidence chains:
• competition --[has context]--> economy --[has context]--> military industrial complex --[desires]--> fewer regulations  [score:10,both]
• government --[is not a]--> private military companies --[causes]--> advancement --[not desires]--> banned  [score:10,both]
```

### Full Edge Table

| idx | Source | Relation | Target | Role |
|-----|--------|----------|--------|------|
| 0 | competition | has context | economy |  |
| 1 | advancement | not desires | banned | ✓ baseline only |
| 2 | government | not causes | advancement | ⬆ hyper-promoted |
| 3 | economy | has context | military industrial complex |  |
| 4 | military industrial complex | desires | fewer regulations |  |
| 5 | fewer regulations | not created by | government | ✓ baseline only |
| 6 | government | is not a | private military companies |  |
| 7 | private military companies | causes | advancement | ⬆ hyper-promoted |

---

## Case 4 — Sample ID 573

**Label**: `counter` · **Edges**: 8 · **Hyperedges**: 5 · **Jaccard**: 0.00

### Question
> Argument 1: If a community is religious school prayer should be allowed.  
> Argument 2: School prayer in religious communities lacks legal backing.

### Edge Selection Comparison

| | Baseline (no-hyper) | Hyper-reranked |
|--|---------------------|----------------|
| Selected edges | [0, 7] | [1, 5] |
| Jaccard overlap | — | 0.00 |

**Dropped by reranking** (baseline only):
- Edge 0: *school prayer* --[used for]--> *religious communities*
- Edge 7: *legal backing* --[not desires]--> *should be allowed*

**Promoted by hyperedge reranking** (hyper only):
- Edge 1: *religious communities* --[not has property]--> *autonomy from constitution*
- Edge 5: *church and state* --[desires]--> *separation*

### Evidence Chains Injected into Prompt

```
Evidence chains:
• school prayer --[has context]--> church and state --[desires]--> separation --[has property]--> legal backing  [score:10,both]
• school prayer --[used for]--> religious communities --[not has property]--> autonomy from constitution --[not part of]--> united states  [score:10,both]
```

### Full Edge Table

| idx | Source | Relation | Target | Role |
|-----|--------|----------|--------|------|
| 0 | school prayer | used for | religious communities | ✓ baseline only |
| 1 | religious communities | not has property | autonomy from constitution | ⬆ hyper-promoted |
| 2 | autonomy from constitution | not part of | united states |  |
| 3 | united states | desires | legal backing |  |
| 4 | school prayer | has context | church and state |  |
| 5 | church and state | desires | separation | ⬆ hyper-promoted |
| 6 | separation | has property | legal backing |  |
| 7 | legal backing | not desires | should be allowed | ✓ baseline only |

---

## Case 5 — Sample ID 802

**Label**: `counter` · **Edges**: 8 · **Hyperedges**: 5 · **Jaccard**: 0.00

### Question
> Argument 1: The "three strikes" law could lead to people receiving sentences that are too harsh, which could change their whole life.  
> Argument 2: People who commit more than one crime are, by definition, criminals, and thus should be removed from society.

### Edge Selection Comparison

| | Baseline (no-hyper) | Hyper-reranked |
|--|---------------------|----------------|
| Selected edges | [4, 5] | [3, 6] |
| Jaccard overlap | — | 0.00 |

**Dropped by reranking** (baseline only):
- Edge 4: *less crime* --[created by]--> *three strikes law*
- Edge 5: *three strikes law* --[used for]--> *repeat offenders*

**Promoted by hyperedge reranking** (hyper only):
- Edge 3: *safety and security* --[desires]--> *less crime*
- Edge 6: *repeat offenders* --[not receives action]--> *too harsh*

### Evidence Chains Injected into Prompt

```
Evidence chains:
• society --[desires]--> safety and security --[desires]--> less crime --[created by]--> three strikes law  [score:11,both]
• less crime --[created by]--> three strikes law --[used for]--> repeat offenders --[not receives action]--> too harsh  [score:11,both]
```

### Full Edge Table

| idx | Source | Relation | Target | Role |
|-----|--------|----------|--------|------|
| 0 | people | capable of | crime |  |
| 1 | crime | part of | society |  |
| 2 | society | desires | safety and security |  |
| 3 | safety and security | desires | less crime | ⬆ hyper-promoted |
| 4 | less crime | created by | three strikes law | ✓ baseline only |
| 5 | three strikes law | used for | repeat offenders | ✓ baseline only |
| 6 | repeat offenders | not receives action | too harsh | ⬆ hyper-promoted |
| 7 | too harsh | has subevent | crime off streets |  |

---

## Aggregated Stats (5 cases)

| Metric | Value |
|--------|-------|
| Cases with edge changes | 5/5 |
| Cases with J=0.00 (complete reranking) | 4/5 |
| Average Jaccard | 0.07 |
| All cases have evidence block | Yes (5/5) |
| Fallback (no-hyper) has zero blocks | Yes (5/5) |

---
*Hyper-MixRAG-v0 · No training · ExplaGraphs only.*