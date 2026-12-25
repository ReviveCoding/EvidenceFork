# Frozen prediction heads

The [weight release](https://github.com/ReviveCoding/EvidenceFork/releases/tag/weights-v0.1.0) includes the final full-training-split heads at seeds 17, 29 and 43. It contains 18 parameter files and two settings files. The repository pins the file digests and the decision settings. The encoders, sentence representations, evaluation records and labels are separate.

## Check the installation

Use Python 3.11 from the repository root. Put `evidencefork-heads.zip` in that directory.

```bash
python -m pip install -e ".[models]" safetensors
python -m zipfile -e evidencefork-heads.zip weights
python -m evidencefork.infer_e3 weights --seed 17
python -m evidencefork.infer_e4 weights --seed 17
python verify.py
```

With no input files, both commands use synthetic data. The E4 example chooses passage index 0 with confidence about 0.58155. The last command checks published aggregates independently of head inference.

## Score encoded examples

Run each command for seeds 17, 29 and 43. The scripts preserve input order and write one JSON object per line.

```bash
python -m evidencefork.infer_e3 weights --seed 17 --wikiqa questions.jsonl --hidden hidden.npy
python -m evidencefork.infer_e3 weights --seed 17 --sharc dialogue.npy
python -m evidencefork.infer_e4 weights --seed 17 --rows passages.jsonl --arrays mini.npz
```

### WikiQA

Each JSON line supplies `question`, `title`, `sentences` and `scores`. Supply one TANDA Large score per sentence. The NPY matrix has 1,024 columns, with sentence vectors concatenated in question order. The trained head uses the first state's log probability and the seed-specific threshold in `e3.json`. A prediction of -1 means abstention. Other values are zero-based sentence indices. Include questions with no correct answer.

### ShARC

Supply a float matrix of shape (N, 486). Concatenate 280 aggregate rule and text features, 110 chronological dialogue descriptors, 24 inference features from the NLI encoder and the 72 descriptors produced by `evidencefork.dialogue.batch`. The three tree ensembles estimate relevance, sufficiency and the conditional Yes probability. The output order is Yes, No, More and Irrelevant. For macro accuracy, score More as the follow-up class. The head does not generate follow-up text.

### TyDi QA English

Start from one to four BM25 passages per question, before review. Each line has `q`, `title`, `ss` (passages), `bm` (BM25 scores), `idx` (original passage indices), `count`, `lengths`, `offset` and `mean`. See [the feature builder](../evidencefork/passages.py) and the synthetic input in [infer_e4.py](../evidencefork/infer_e4.py). The NPZ contains a flat score array `s` and a 384-column hidden matrix `h` from the MS MARCO MiniLM-L6-v2 cross-encoder in the same flattened order. The list head supplies passage and abstention logits. The review head uses the archived switch cost and risk penalty. The output is the original passage index or -1 for abstention.

## Compare with the study

| Candidate | Examples per seed | Mean score | Choices matching the archived predictions |
|---|---:|---:|---:|
| WR4-Etarget | 633 | 68.12% F1 | 1,899 / 1,899 |
| SR4-Elogic | 8,276 | 74.57% macro accuracy | 24,828 / 24,828 |
| W/mini/stack/gate/7a/E4 | 1,031 | 45.74% passage F1 | 3,093 / 3,093 |

The comparison used the stored encoder outputs. WikiQA matched every answer decision and preserved the top-scoring sentence. ShARC matched all four class probabilities. TyDi matched every passage or abstention. The largest absolute confidence difference was below 0.0000002.

Score each seed before averaging. Compute WikiQA F1 as twice the number of correct answers divided by the sum of answered and answerable questions. For ShARC, average recall across the four classes. For TyDi, use English Primary SelectP passage scoring. The archived counts of correct, predicted and reference passages were (225, 412, 597), (234, 406, 597) and (225, 382, 597). Averaging the three F1 scores gives 0.457413. The tuned MiniLM alternative scored 46.49%.

See [dataset sources and replay scope](reproduction.md) and [the comparisons](results.md). Rebuilding the original feature matrices requires the upstream extraction pipelines. Replaying these heads checks the published runs without establishing performance on a new sample.
