# Evaluation record

[Overview](../README.md) · [Methods](methods.md) · [Running the checks](reproduction.md)

## Public benchmark comparisons

The table places the practical comparisons alongside the original selection criteria. Scores are percentages. Differences use unrounded values. The last two columns give the paired difference in percentage points and the original one-sided Holm-adjusted p-value where applicable.

| Task | Comparison system | Baseline | Candidate | Difference | Holm p |
|---|---|---:|---:|---:|---:|
| WikiQA | MiniLM + threshold | 54.30 | 68.12 | +13.82 | .0018 |
| WikiQA | Qwen3-0.6B + threshold | 53.79 | 68.12 | +14.33 | .0018 |
| WikiQA | Adapted MiniLM | 62.98 | 68.12 | +5.15 | .2717 |
| WikiQA | TANDA Large + null candidate | 69.63 | 68.12 | −1.51 | 1.0000 |
| WikiQA | Matched direct head | 68.49 | 68.12 | −0.37 | 1.0000 |
| ShARC | Class-balanced RoBERTa-base | 60.53 | 74.57 | +14.04 | .0018 |
| ShARC | RoBERTa + compact graph | 60.97 | 74.57 | +13.60 | .0018 |
| ShARC | Matched direct tree | 74.49 | 74.57 | +0.09 | 1.0000 |
| ShARC | Author DGM | 80.66 | 74.57 | −6.09 | 1.0000 |
| TyDi English | MiniLM + threshold | 37.10 | 45.74 | +8.64 | secondary |
| TyDi English | Qwen3-0.6B + threshold | 39.60 | 45.74 | +6.15 | secondary |
| TyDi English | MiniLM list + null | 42.44 | 45.74 | +3.30 | secondary |
| TyDi English | Matched general branch | 45.32 | 45.74 | +0.42 | 1.0000 |
| TyDi English | Selected MiniLM control | 46.49 | 45.74 | −0.75 | 1.0000 |
| TyDi English | Selected TANDA control | 50.05 | 45.74 | −4.30 | 1.0000 |

The practical baselines use local model weights. Examples of the underlying technology include [Haystack reranking with MiniLM](https://docs.haystack.deepset.ai/docs/3.4/huggingfaceteiranker), [Alibaba Cloud's Qwen3 ranking service](https://help.aliyun.com/en/open-search/ai-search-open-platform/ranker-api-details) and [RoBERTa in Amazon Customer Service](https://aclanthology.org/2025.emnlp-industry.72/). The experiments involved no commercial API calls. These results cannot establish a performance difference against a deployed product.

### Answer triggering and dialogue

[All E3 comparisons](../results/e3_paired.csv) · [CPU measurements](../results/cpu.csv)

WikiQA scores a system that selects a sentence or declines to answer on 633 questions. The agreement head (WR4-Etarget) uses TANDA Large at inference and a second ranker for auxiliary targets during training. The simpler MiniLM and Qwen3 configurations use a threshold selected on training folds. Moving between encoders changes the system budget. Holding the encoder and targets fixed, the direct head scored 0.37 points higher, with a difference interval crossing zero.

ShARC scores the average recall across Yes, No, More and Irrelevant for 8,276 examples. SR4-Elogic combines evidence features with conditional histogram trees. The class-balanced reference reads RoBERTa representations. Missed follow-ups fell from 1,339 to 775.3 per seed, while unnecessary questions increased from 924.7 to 1,007. When a binary decision had to contradict the latest yes/no reply, accuracy was 29.80% against DGM's 66.08% on 961 examples.

| Configuration | Mean of median CPU times (ms) | Mean p95 (ms) |
|---|---:|---:|
| WikiQA · MiniLM | 39.71 | 111.21 |
| WikiQA · Qwen3 Q8_0 | 2,137.28 | 5,298.49 |
| WikiQA · WR4-Etarget | 1,066.51 | 2,938.51 |
| ShARC · class-balanced RoBERTa | 97.92 | 184.13 |
| ShARC · SR4-Elogic | 36.76 | 66.40 |

The CPU was an Intel Core i9-13900HX. Timings allocate shared encoder and batch time to the systems that used them. Input length, batching, cache state and machine load varied. The measurements describe this offline implementation.

### English passage selection

[All 239 E4 comparisons](../results/e4_paired.csv)

TyDi QA Primary SelectP used 1,031 public English validation questions in 929 groups. The same BM25 top four were available to each ranker. The MiniLM comparison holds the encoder fixed. E4 adds learned list signals, review training and a switching policy. The +8.64 point difference against a threshold therefore includes several changes.

Of 597 answerable questions, the shared candidate generator retrieved a correct passage in 342. E4 answered 228 correctly on average. The 369 remaining errors include 255 retrieval misses, 88.7 abstentions with a correct passage available and 25.3 incorrect selections with a correct passage available. Against the selected same-encoder control, E4 avoided nine spurious answers on unanswerable questions and lost eight correct passages per seed. The Brier score for decision correctness improved from 0.20697 to 0.20345 while passage F1 fell.

### Function selection

[BFCL Live comparisons](../results/bfcl.csv)

Using local Hammer2.1-0.5B Q8_0 proposals, the evidence selector matched the expected function and arguments on 770 of 1,351 Live AST examples, compared with 668 for majority vote. The difference was +7.55 points [5.66, 9.37]. The schema-constrained baseline reached 767, leaving +0.22 points [−2.35, 2.80]. On a separate set of 884 irrelevant requests, false calls rose from 117 for voting to 149 for evidence selection. These diagnostic results cover four AST categories and separate relevance checks. No full leaderboard submission was made.

## Inference and selection

The studies paired predictions by question or group and used 10,000 cluster bootstrap draws for the reported two-sided percentile intervals. Intervals are marginal. One-sided permutation tests used the same group for all seeds. Seeds 17, 29 and 43 measure training variation and do not increase the independent sample count. Fixed predictions were reused.

- E3 controlled 18 planned comparisons across WikiQA and ShARC. The three highlighted wins passed that correction. The decision to emphasize them came after scoring.
- E4 reserved nine primary slots. Six unused slots entered the correction with p = 1. None of the three tested primary differences passed. Among the 239 comparisons, 53 have only the seed-17 contrast. The two threshold comparisons use all three seeds. Multiplying their individual permutation p-values by 239 yields 0.0239 each. This sensitivity analysis is post hoc and leaves the original decision unchanged.
- BFCL comparisons are descriptive. Training exposure of external pretrained checkpoints to public examples cannot be ruled out.

## Simulated policies

[48 paired groups](../results/v62_groups.csv) · [Diagnostic totals](../results/diagnostics.csv)

Each v6.2 strategy processed the same 18,432 requests over three seeds. Proposals came from a common rule. R3T chose a fixed order by enumerating all initial orders under a uniform prior. Both methods could stop early and replan after new events. R4S adapted to answers and reduced the scope of revalidation.

| Strategy | Order | Scope | Cost per request |
|---|---|---|---:|
| R3T | Fixed | Full | 0.0394403 |
| R3S | Fixed | Selective | 0.0390719 |
| R4 | Adaptive | Full | 0.0377413 |
| R4S | Adaptive | Selective | 0.0374212 |

R4S saved 5.12% versus R3T and cost less in 40 of 48 groups. The absolute saving was 0.002019 simulated units [0.001095, 0.002978]. Mean eligible completion changed from 93.12% to 93.18%, a paired difference of +0.054 points [−0.182, +0.297]. The joint cost and completion noninferiority test passed with Holm p = 0.000213. R5 reached 0.0372673, below R4S. The result concerns the prespecified comparison with R3T.

In a separate v8 study, selective updates preserved every observed intermediate clause state and reduced checks from 72 to 21.97 per trajectory. Change detection and dependency lookup still cost time. An E2 intervention increased paired success on 1,536 long-rule pairs from 56.92% to 100%. Simple state temperature scaling at 0.125 also reached 100%. This bounded synthetic test supports the failure diagnosis and cannot certify behavior in deployment.
