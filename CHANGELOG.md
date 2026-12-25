# EvidenceFork v0.1.0

This first public release includes CPU decision models for answer triggering, dialogue and passage review, a function proposal selector, exact small-rule planners, synthetic examples and aggregate benchmark tables.

## Selected findings

| Evaluation | Reference | EvidenceFork | Change |
|---|---:|---:|---:|
| WikiQA answer triggering F1 vs Qwen3-Reranker-0.6B with a threshold | 53.79 | 68.12 | +14.33 points |
| ShARC macro accuracy vs class-balanced RoBERTa-base | 60.53 | 74.57 | +14.04 points |
| TyDi English passage F1 vs thresholding the same frozen MiniLM | 37.10 | 45.74 | +8.64 points |

The reference systems were chosen for this summary after evaluation. The original development-selected controls scored 69.63, 80.66 and 46.49, respectively. Model replacement criteria were not met. A separate simulated comparison saved 5.12% in total cost relative to an optimized fixed order while meeting the completion noninferiority margin.

## Using this release

Download the ZIP and its SHA-256 checksum. From the extracted directory run `python verify.py` and `python -m examples.demo` with Python 3.10 or newer. The [reproduction guide](https://github.com/ReviveCoding/EvidenceFork/blob/v0.1.0/docs/reproduction.md) covers the optional CPU models and full tests.

The archive contains aggregate results and model components. It excludes external datasets, learned weights and example-level evaluation records. See the [full comparison record](https://github.com/ReviveCoding/EvidenceFork/blob/v0.1.0/docs/results.md) for tradeoffs and statistical scope.
