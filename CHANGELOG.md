# EvidenceFork prediction heads

This release adds the full-fit WikiQA, ShARC and TyDi QA English heads for seeds 17, 29 and 43. All 29,820 answer, class or passage decisions agreed with the original runs when supplied the same upstream features. The largest confidence difference was below 0.0000002.

The [inference guide](https://github.com/ReviveCoding/EvidenceFork/blob/main/docs/heads.md) gives the input schemas, CPU commands and per-task scoring rules. The archive contains only fitted heads, normalization parameters and decision settings. Encoders and example-level data are excluded. The published rankings and statistical conclusions are unchanged.

# EvidenceFork v0.1.0

EvidenceFork pairs decisions before and after a change in evidence. This release includes CPU models for answer selection and dialogue, a selector for proposed function calls, and exact planners for small rules.

## Research brief

The [one-page research brief (PDF)](docs/EvidenceFork_Research_Brief.pdf) compares correct and unnecessary tool calls on BFCL Live, shows when changing the order of checks saves work, and summarizes the ShARC, WikiQA and TyDi English results.

## Technical report

[EvidenceFork · When to Revise a Decision and Which Evidence to Recheck](docs/EvidenceFork_Technical_Report.pdf) · [LaTeX source](docs/EvidenceFork_Technical_Report.tex)

The report adds a fixed-priority policy that skips irrelevant checks at no cost. It matches the adaptive optimum on all 256 three-variable rules. With four variables, the adaptive policy saves a quarter of a check on average for 13,792 of 65,536 rules and ties on the rest. The result assumes independent fair bits and unit check costs. Appendix B includes the enumeration code.

The report also gives matched benchmark comparisons, paired intervals and a breakdown of errors that reranking cannot repair. The new analysis accompanies v0.1.0. The original tag, ZIP and checksum are unchanged.

## Benchmark results

| Task | Local baseline | Reference score | EvidenceFork | Change |
|---|---|---:|---:|---:|
| WikiQA answer triggering F1 | Qwen3-Reranker-0.6B Q8_0 + threshold | 53.79% | 68.12% | +14.33 pp |
| WikiQA answer triggering F1 | MiniLM-L6-v2 + threshold | 54.30% | 68.12% | +13.82 pp |
| ShARC macro accuracy | Class-balanced RoBERTa-base | 60.53% | 74.57% | +14.04 pp |
| TyDi English passage F1 | Same frozen MiniLM + threshold | 37.10% | 45.74% | +8.64 pp |

We chose these comparisons for discussion after scoring. The WikiQA and ShARC differences remained significant after Holm correction across 18 planned tests (p = 0.0018). The TyDi comparison was secondary (post hoc Bonferroni p = 0.0239 across 239 comparisons). The two TyDi systems shared the same BM25 top four. EvidenceFork added list scoring, review training and a switching policy.

On ShARC, median CPU time fell from 97.92 to 36.76 ms per example. The model missed 42.1% fewer required follow-ups and asked 8.9% more unnecessary ones. These offline timings average per-seed medians from local batches. Input sizes and computation differed. No commercial API was tested.

The original development-selected controls scored 69.63% on WikiQA, 80.66% on ShARC and 46.49% on TyDi English. We retained those controls. The [evaluation record](https://github.com/ReviveCoding/EvidenceFork/blob/v0.1.0/docs/results.md) includes paired intervals, the BFCL diagnostic and the original selection criteria.

## Verification and decision boundaries

Across 18,432 simulated requests per policy, adaptive ordering and selective rechecks reduced mean cost by 5.12% against an optimized fixed order. Cost fell in 40 of 48 paired policy groups. Eligible completion moved from 93.12% to 93.18%, meeting a prespecified noninferiority margin of two percentage points (joint Holm-adjusted p = 0.000213). Both policies received the same rule-based proposals.

The [planner](https://github.com/ReviveCoding/EvidenceFork/blob/v0.1.0/evidencefork/planning.py) minimizes expected checks for independent, equally likely binary facts with unit costs. Across all 256 three-variable rules, the adaptive optimum saved half a check in expectation on 24 and matched the best fixed order on 232. This guarantee concerns the small-rule model. The simulated cost comparison also includes recovery.

A [closed-form execution threshold](https://github.com/ReviveCoding/EvidenceFork/blob/v0.1.0/docs/methods.md#a-change-in-evidence) exposed a failure in one fitted policy. Its readiness score could reach at most 0.690, while execution required at least 0.760. Swapping only the confirmation branch restored 129 executions. The reverse swap removed all 129.

## Run the checks

Download `EvidenceFork-0.1.0.zip` and its SHA-256 file. Run these commands from the extracted directory with Python 3.10 or later.

```bash
python verify.py
python -m examples.demo
```

The [reproduction guide](https://github.com/ReviveCoding/EvidenceFork/blob/v0.1.0/docs/reproduction.md) covers the full CPU tests. The archive includes model components, synthetic examples and aggregate tables. Repeating the corpus experiments requires external datasets, encoders, checkpoints and the experiment infrastructure.
