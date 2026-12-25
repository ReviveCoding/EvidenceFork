# Reproduction guide

The release supports three levels of inspection. All commands run from the repository root.

## 1. Recalculate reported contrasts

```bash
python verify.py
```

This requires only Python 3.10 or newer. It checks the six CSV files against [SHA256SUMS](../results/SHA256SUMS), recomputes paired differences, checks seed means and Holm adjustments, and recomputes the simulation savings from 48 groups. The intervals and raw permutation p-values come from the archived evaluations. Rebuilding them requires the underlying prediction pairs.

| File | Unit | Reading the columns |
|---|---|---|
| [e3_paired.csv](../results/e3_paired.csv) | One system comparison | W = WikiQA, S = ShARC. Scores are proportions. Differences and intervals are in percentage points. Blank Holm values denote comparisons outside the 18-test family. |
| [e4_paired.csv](../results/e4_paired.csv) | One TyDi English comparison | Scores, differences and intervals are proportions. Blank seed columns mean a single-seed comparison. The candidate column follows the available paired seeds. |
| [bfcl.csv](../results/bfcl.csv) | Endpoint and comparator | Scores are proportions. Differences are percentage points. A positive difference is unfavorable for false calls and misses. |
| [cpu.csv](../results/cpu.csv) | One configuration and seed | The median and p95 columns are seconds per item. A fixed encoder and fixed decision rule have one record. |
| [v62_groups.csv](../results/v62_groups.csv) | One anonymized policy group | The control is R3T, the candidate R4S. Positive completion differences favor R4S. Cost savings are one minus the ratio of means. |
| [diagnostics.csv](../results/diagnostics.csv) | Published summary statistic | Counts and rounded rates are labeled separately. Single values in the baseline column are diagnostic totals. |

For example, `W/mini/stack/gate/7a/E4` is the English passage system with a MiniLM encoder, raw and learned list features and the 7a review head. The `7b` path denotes a loss ablation. It has no connection to a seven-billion-parameter language model.

## 2. Exercise the models on synthetic inputs

```bash
python -m examples.demo
python -m pip install -e ".[models]"
python -m examples.review
python -m unittest discover -s tests -v
```

The numerical checks use CPU tensors. The full suite covers all 256 Boolean rules of three arguments, minimal certificates, sparse updates, switch metrics, decision thresholds, synthetic function proposals, decision tree training, the masked loss identity, answer triggering and a fitted passage head. Tests for optional packages skip when those packages are absent. The reference run used Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1 and PyTorch 2.9.1 CPU.

- [Answer triggering](../evidencefork/answer.py) takes rows of question, title and candidate sentences. Supply one score vector per list and a hidden matrix with one row per sentence in flattened order. Use training-only peer scores for the agreement target.
- [Dialogue](../evidencefork/dialogue.py) takes a rule, question, scenario and list of question/reply pairs. The feature function returns 72 numeric descriptors. The benchmark also used upstream semantic and conversational features. Supply those columns separately when fitting the classifier.
- [Review](../evidencefork/review.py) consumes scores, initial indices, attributes, links and a Boolean mask. The [CPU example](../examples/review.py) provides the passage schema. For a stacked input, pass the additional list logits under `s` and the null logit under `nu`. Fit upstream scores out of fold. Tune decision thresholds and penalties on training groups only.
- [Tool selection](../evidencefork/tools.py) reads strings containing candidate calls and returns proposed strings. It has no execution client. Its type checks cover only the subset used in the study.

## 3. Scope of a corpus rerun

The [pretrained heads](heads.md) run on supplied encoder outputs. The release omits private run orchestration, split keys, raw records, hidden representations and prediction-level files. Training on the synthetic example exercises the computation and will not reproduce the benchmark tables. The classification and review functions expect caller-supplied features. When using public corpora, follow their respective terms.

| Benchmark | Evaluation scope | Source |
|---|---|---|
| WikiQA | Full answer triggering, including unanswerable questions | [Microsoft Research](https://www.microsoft.com/en-us/download/details.aspx?id=52419) |
| ShARC | Four-way decision accuracy | [ShARC](https://sharc-data.github.io/) |
| TyDi QA | Primary SelectP, English validation only | [Google Research](https://github.com/google-research-datasets/tydiqa) |
| BFCL v4 | Live AST and separate relevance diagnostics | [Gorilla, pinned benchmark revision](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard) |

Model references include [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B), [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base), [TANDA](https://github.com/amazon-science/wqa_tanda), [DGM](https://github.com/ozyyshr/DGM) and [Hammer2.1-0.5b](https://huggingface.co/MadeAgents/Hammer2.1-0.5b). None of their parameters are bundled.
