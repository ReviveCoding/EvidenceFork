# EvidenceFork

When an approval changes, an agent may need to stop. When a second source repeats the same evidence, the right decision may stay the same. EvidenceFork measures both cases and asks how much verification each decision needs.

[Results](docs/results.md) · [Methods](docs/methods.md) · [Reproduction guide](docs/reproduction.md) · [Release notes](CHANGELOG.md)

## Results on public benchmarks

The comparisons below use locally run versions of practical retrieval and classification baselines. They were selected for discussion after evaluation. Each row compares systems on the same questions. The last column gives the paired difference in percentage points and the unadjusted 95% cluster bootstrap interval.

| Task and metric | Reference system | Reference | EvidenceFork | Difference [95% CI] |
|---|---|---:|---:|---:|
| WikiQA · answer triggering F1 | Qwen3-Reranker-0.6B, Q8, threshold | 53.79 | 68.12 | +14.33 [9.38, 19.34] |
| WikiQA · answer triggering F1 | MS MARCO MiniLM-L6-v2, threshold | 54.30 | 68.12 | +13.82 [8.42, 19.34] |
| ShARC · decision macro accuracy | RoBERTa-base, class-balanced classifier | 60.53 | 74.57 | +14.04 [11.52, 16.48] |
| TyDi QA English · passage F1 | MS MARCO MiniLM-L6-v2, threshold | 37.10 | 45.74 | +8.64 [6.14, 11.19] |
| TyDi QA English · passage F1 | Qwen3-Reranker-0.6B, threshold | 39.60 | 45.74 | +6.15 [2.90, 9.51] |

On ShARC, the mean of the per-seed median CPU times fell from 97.92 to 36.76 ms per example. The model missed fewer necessary follow-up questions and asked more unnecessary ones. On WikiQA, the TANDA Large system was faster than the local Qwen3 configuration and slower than MiniLM.

Where the advantage ends. The development-selected references reached 69.63 on WikiQA, 80.66 on ShARC and 46.49 on TyDi with the same MiniLM encoder. The original replacement criteria were not met. The [complete comparisons](docs/results.md) retain those outcomes, the hypothesis families and the compute differences.

## Run a first check

From a checkout, use Python 3.10 or newer. The first three commands need only the standard library.

```bash
python verify.py
python -m examples.demo
python -m unittest discover -s tests -p test_core.py -v
```

The demo asks which approval applies to an account. Querying account type first lets the next check depend on the answer. Across all eight equally likely assignments, the best fixed order needs 2.5 checks on average and the adaptive order needs 2.0.

```python
from evidencefork.planning import dynamic, fixed, truth_table

rule = truth_table(3, lambda company, business, personal: business if company else personal)
print(fixed(rule, 0, 0, 3)[0])    # 2.5
print(dynamic(rule, 0, 0, 3)[0])  # 2.0
```

For the CPU models and the full tests, install the optional dependencies in a virtual environment.

```bash
python -m pip install -e ".[models]"
python -m unittest discover -s tests -v
python -m examples.review
```

## What the experiments isolate

- Adaptive verification. With common rule-based proposals, changing query order and certificate scope reduced mean simulated cost by 5.12% across 18,432 requests per strategy. Completion met the prespecified two-point noninferiority margin. The unit of inference was the policy group, with 48 paired groups.
- Action suppression. An upper bound on readiness explains why one learned policy could never choose execution. Swapping the confirmation branch restored 129 decisions. The reverse intervention removed all 129.
- Candidate availability. In BFCL Live, 460 of 581 failed function selections had no correct proposal. In TyDi English, 255 of 597 answerable questions lacked a correct passage in the shared top four. A selector confined to those candidates cannot fix those cases.

## Repository guide

| Location | Contents |
|---|---|
| [Planning](evidencefork/planning.py) and [purchase](evidencefork/purchase.py) | Minimal certificates, fixed and adaptive orders, exact value of information |
| [Decisions](evidencefork/decisions.py) | Paired evaluation, action thresholds and incremental clause updates |
| [Answer](evidencefork/answer.py) and [dialogue](evidencefork/dialogue.py) | Agreement supervision and conditional decision trees |
| [Passages](evidencefork/passages.py) and [review](evidencefork/review.py) | Candidate features, duplicate-aware routing and a trainable review head |
| [Tools](evidencefork/tools.py) | Offline selection among proposed calls without invoking a tool |
| [Aggregates](results/) | All 89 E3, 239 E4 and 65 BFCL comparisons, CPU summaries and paired simulation costs |

This release provides model components, synthetic examples and arithmetic checks on archived aggregates. Full corpus reruns require the original external datasets, encoders, fitted checkpoints and experiment infrastructure. No example-level research records, model weights or private evaluation materials are distributed.

Jinwoo Bae · [How to cite](CITATION.cff)
