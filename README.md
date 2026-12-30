# EvidenceFork

When an approval expires, an agent may need to stop. When a second source repeats the same evidence, the right action may stay the same. EvidenceFork tests both cases by changing the evidence for a fixed request. A pair passes only when both decisions are correct. The evaluation counts unnecessary changes separately.

On 18,432 simulated requests, adapting the query order to each answer and rechecking only the necessary evidence reduced mean cost by 5.12% versus an optimized fixed order with full rechecks. Eligible completion met the prespecified noninferiority criterion. [Paired policy results](docs/results.md)

[Research brief (1-page PDF)](docs/EvidenceFork_Research_Brief.pdf) · [Technical report (PDF)](docs/EvidenceFork_Technical_Report.pdf) · [LaTeX source](docs/EvidenceFork_Technical_Report.tex)

[Quick start](#quick-start) · [Benchmark tables](docs/results.md) · [Derivations](docs/methods.md) · [Reproduction guide](docs/reproduction.md) · [Release notes](CHANGELOG.md)

[Pretrained prediction heads](https://github.com/ReviveCoding/EvidenceFork/releases/tag/weights-v0.1.0) · [Run inference](docs/heads.md)

## Benchmark results

On 8,276 ShARC examples, EvidenceFork reached 74.57% macro accuracy. Class-balanced RoBERTa-base scored 60.53%, a direct classifier with the same features scored 74.49%, and the development-selected DGM control scored 80.66%. The estimated gain from the conditional structure was 0.09 percentage points (95% interval −0.57 to 0.73).

Compared with class-balanced RoBERTa-base, EvidenceFork scored 14.04 percentage points higher and missed 42.1% fewer necessary follow-up questions, while asking 8.9% more unnecessary ones. Median CPU time fell 62.46%, from 97.92 to 36.76 ms per example.

We selected these local comparisons for discussion after scoring. Each row uses the same examples for both systems. Scores are percentages. Differences are percentage points with unadjusted 95% paired cluster bootstrap intervals.

| Task | Baseline | Baseline score | EvidenceFork | Difference [95% CI] |
|---|---|---:|---:|---:|
| WikiQA · answer triggering F1 | Qwen3-Reranker-0.6B Q8_0 + threshold | 53.79 | 68.12 | +14.33 [9.38, 19.34] |
| WikiQA · answer triggering F1 | MS MARCO MiniLM-L6-v2 + threshold | 54.30 | 68.12 | +13.82 [8.42, 19.34] |
| ShARC · decision macro accuracy | Class-balanced RoBERTa-base | 60.53 | 74.57 | +14.04 [11.52, 16.48] |
| TyDi QA English · passage F1 | MS MARCO MiniLM-L6-v2 + threshold | 37.10 | 45.74 | +8.64 [6.14, 11.19] |
| TyDi QA English · passage F1 | Qwen3-Reranker-0.6B + threshold | 39.60 | 45.74 | +6.15 [2.90, 9.51] |
| BFCL v4 Live · function and argument accuracy | Majority vote over the same proposals | 49.44 | 56.99 | +7.55 [5.66, 9.37] |

The three WikiQA and ShARC differences remained significant after Holm correction across 18 planned tests (p = 0.0018). Both TyDi threshold comparisons were secondary (p = 0.0239 each after a post hoc Bonferroni correction across 239 comparisons). BFCL covers four Live AST categories.

### How much depends on the baseline?

The [controls selected on development data](docs/results.md) outscored EvidenceFork on all three language tasks. TANDA Large with a null option reached 69.63% on WikiQA, DGM reached 80.66% on ShARC, and a tuned MiniLM alternative reached 46.49% on TyDi English. We retained those controls.

- WikiQA used 633 questions. EvidenceFork ran TANDA Large at inference. Median time was 1,067 ms per question, versus 2,137 ms for Qwen3 and 40 ms for MiniLM.
- For ShARC, EvidenceFork used conditional trees with semantic and rule features. A direct classifier with the same features reached 74.49%. The difference of +0.09 points [−0.57, 0.73] leaves the contribution of the conditional structure uncertain.
- TyDi QA used 1,031 English questions. The MiniLM comparison held the encoder and BM25 top four fixed. The gain includes a trained list scorer, a review head and a switching policy.
- On BFCL Live, evidence review returned 770 correct calls out of 1,351, compared with 668 for voting and 767 for schema-constrained decoding. On 884 separate irrelevant requests, the same systems made 149, 117 and 671 false calls, respectively. [Section 8 of the report](docs/EvidenceFork_Technical_Report.pdf) gives paired intervals and the cost tradeoff.

[CPU times](results/cpu.csv) average per-seed medians on an Intel Core i9-13900HX. Batching, encoder work and input sizes differed. No commercial service was benchmarked.

### What the dialogue model preserves

The [conditional model](evidencefork/hierarchy.py) uses three probabilities. Let $p$ denote relevance, $q$ sufficiency given relevance and $y$ a positive verdict given both. The probabilities for Yes, No, More and Irrelevant are

$$
(pqy,\;pq(1-y),\;p(1-q),\;1-p).
$$

Any strictly positive distribution over the four labels determines a [unique triple](docs/methods.md#dialogue) $(p,q,y)$. This lets the model route supervision without excluding any interior distribution. An irrelevant example contributes $-\log(1-p)$ to the loss, with zero gradient for the sufficiency and verdict logits.

## How much verification is necessary?

Each policy processed the same 18,432 simulated requests with a common rule-based proposer. Both could stop early and replan after new events. R4S also adapted the query order to each answer and rechecked only the evidence needed to justify the decision.

| Policy | Mean simulated cost per request | Eligible completion | Restarts |
|---|---:|---:|---:|
| Optimized fixed order, full recheck (R3T) | 0.039440 | 93.12% | 1,164 |
| Adaptive order, selective recheck (R4S) | 0.037421 | 93.18% | 1,038 |

R4S cut mean simulated cost by 5.12%, with savings in 40 of [48 paired policy groups](results/v62_groups.csv). Eligible completion changed by +0.054 percentage points [−0.182, +0.297]. The lower bound exceeded the prespecified margin of −2 percentage points. The joint test for lower cost and noninferior completion gave Holm-adjusted p = 0.000213. The [four-way comparison](docs/results.md#simulated-policies) separates the effects of order and scope. R5 cost slightly less at 0.037267 per request.

In a separate experiment, incremental updates cut rule checks by 69.5% (72 to 21.97 per trajectory). All intermediate clause states matched full recomputation. The count excludes change detection and dependency lookup.

### Exact planning for small rules

Assume independent, fair binary facts and a unit cost per check. Let $V(s)$ be the minimum expected number of further checks given the facts observed in state $s$. It is zero when all completions agree. Otherwise,

$$
V(s) = 1 + \min_{i\,\mathrm{unknown}} \frac{V(s_{i=0}) + V(s_{i=1})}{2}.
$$

Each possible first check leaves two smaller problems. Assuming optimal solutions for those smaller problems, minimizing their expected cost over the first check gives the optimum for the current state. Any fixed order with early stopping is also an admissible adaptive policy, so the adaptive optimum can never require more checks in expectation under these assumptions. This bound applies to check counts. The simulation includes additional event and recovery costs.

The fixed planner in v0.1.0 can stop early but follows its list until the decision is known. Of the 256 three-variable Boolean functions, 24 save half a check on average with adaptive ordering. The other 232 tie.

```python
from collections import Counter
from evidencefork.planning import dynamic, fixed

savings = Counter(
    fixed(rule, 0, 0, 3)[0] - dynamic(rule, 0, 0, 3)[0]
    for rule in range(256)
)
assert savings == {0.0: 232, 0.5: 24}
```

#### What if a fixed checklist can skip irrelevant facts?

[Section 4 of the technical report](docs/EvidenceFork_Technical_Report.pdf) adds a stronger control. It keeps a fixed priority and skips a fact at no cost when both values leave the same remaining rule. This closes all 24 gaps on three variables. With four variables, adaptive ordering still saves an expected 0.25 checks on 13,792 of 65,536 functions and ties on the rest.

Appendix A works through a four-variable example. Appendix B contains the Python code for the full enumeration. The simulation did not include this free-skip control, so the 5.12% cost reduction applies to the combined change in order and recheck scope.

## Diagnosing a policy that never acts

Consider an agent choosing between execution, holding and a query. Let $r$ be the probability that the request is ready, $u$ the probability that execution remains possible, $p$ the probability of a positive reply and $c$ the query cost. The respective losses are $4(1-r)$, $r+p(u-r)$ and $c$. Execution wins ties. Comparing its loss with both alternatives gives an exact [execution threshold](evidencefork/decisions.py).

$$
r \ge \max\left(1-\frac{c}{4},\frac{4-pu}{5-p}\right).
$$

In one synthetic experiment, the model multiplied a permission score by three confirmation scores. Their upper bounds implied $r \le a_{\max}q_{\max}^3 \approx 0.689799$. Even at the highest query cost, $c=0.96$, execution required $r \ge 0.76$. No input could close that gap.

Replacing only the confirmation branch restored 129 executions in the diagnostic sample. The reverse swap removed all 129. On 1,536 held-out synthetic pairs with longer rules, calibration raised paired accuracy from 56.92% to 100%. Simple temperature scaling tied that result. The finding is specific to this model and rule family.

### When reranking cannot help

A selector restricted to the supplied candidates can succeed only if the list contains a correct answer. In BFCL, 460 of 581 errors lacked a correct proposal, so even a perfect selector could repair at most 121 of those errors. In TyDi English, the top four contained a correct passage for only 342 of 597 answerable questions, capping recall at 57.29% for this retrieval setup.

## Quick start

From a checkout, use Python 3.10 or newer. These checks use only the standard library.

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

## Repository guide

| Location | Contents |
|---|---|
| [Planning](evidencefork/planning.py) and [purchase](evidencefork/purchase.py) | Minimal certificates, fixed and adaptive orders, exact value of information |
| [Decisions](evidencefork/decisions.py) | Paired evaluation, action thresholds and incremental clause updates |
| [Answer](evidencefork/answer.py) and [dialogue](evidencefork/dialogue.py) | Agreement supervision and conditional decision trees |
| [Passages](evidencefork/passages.py) and [review](evidencefork/review.py) | Candidate features, duplicate-aware routing and a trainable review head |
| [Tools](evidencefork/tools.py) | Offline selection among proposed calls without invoking a tool |
| [Aggregates](results/) | All 89 E3, 239 E4 and 65 BFCL comparisons, CPU summaries and paired simulation costs |

The prediction heads accept precomputed encoder features. Repeating the full corpus experiments requires external datasets and the original feature extraction pipeline. The release excludes third-party encoders, example-level records and private evaluation materials.

Jinwoo Bae · [How to cite](CITATION.cff)
