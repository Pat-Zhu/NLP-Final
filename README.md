# IMDb Review Length and Sentiment Classification

This three-person NLP project will examine how review length relates to the performance of TF-IDF with Logistic Regression, LSTM, and GRU sentiment classifiers. The primary question is whether their relative performance differs across short, medium, and long IMDb reviews. A secondary experiment will compare recurrent models with 128, 256, and 512 token input limits. We will report measured results only after running the experiments.

## Current status

**Step 2 (2026-11-30):** E0 data pipeline and audit completed locally. The official labeled splits were read from a freshly downloaded Stanford archive. The resulting train/validation/test partitions contain 20,000/5,000/25,000 reviews. Six E0 tests pass.

**Step 3 (2026-12-01):** E1 training and evaluation completed locally for TF-IDF + Logistic Regression, LSTM, and GRU. All 12 tests pass. Human review of the E1 code and results is still pending (see [WORK_LOG.md](WORK_LOG.md)). The next step is E2.

**Step 4 (2026-12-03):** E2 completed on one NVIDIA RTX 4070 for both recurrent models at 128, 256, and 512 tokens. All six conditions were trained independently with the same E1 architecture, training split, validation split, test split, vocabulary, seed, and maximum training budget. All 15 tests pass. E3 remains to be done.

## Data and experimental protocol

- The proposal names the [Hugging Face `stanfordnlp/imdb` dataset](https://huggingface.co/datasets/stanfordnlp/imdb), based on the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/). A team member approved using the original Stanford archive after the Hugging Face row API returned HTTP 429 during the full download. E0 reads only its official labeled 25,000-review train and 25,000-review test directories; the unlabeled directory is outside this study.
- Preserve the official test split. Create a stratified 20,000-training / 5,000-validation split from the official train split with seed 42. Save the selected indices and label counts. Do not use the test split for model selection.
- Clean HTML line-break tags and whitespace while retaining the raw text. Define review length as whitespace-separated words in the cleaned, untruncated review. Calculate the 33.3% and 66.7% length cutoffs on the 20,000 training reviews only, then apply those fixed cutoffs to validation and test.
- Fit TF-IDF, neural token vocabulary, and any learned preprocessing statistics on training data only. Use the same review IDs for all model comparisons. Select regularization, checkpoints, and other model choices using validation Macro F1 only.
- Log duplicates and normalization-based candidate matches without silently deleting official examples. Keep raw data separate from generated splits and results.

## Reproduce E0

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pytest -q
py -3.12 scripts/run_data_audit.py --config configs/base.yaml
```

The audit script downloads the Stanford archive on the first run and reuses that local copy on later runs. It sorts source filenames before assigning row indices, saves the exact source archive and JSONL hashes, and writes the split indices. Raw and processed review text is stored under `data/` and ignored by Git.

| E0 output | Location |
| --- | --- |
| Official source archive and JSONL rows | `data/raw/stanford_archive/` |
| Fixed split indices | `data/split_indices.json` |
| Processed train, validation, and test tables | `data/processed/` |
| Audit, summary, smoke check, configuration snapshot, and length histogram | `results/e0/` |

Observed E0 counts are 20,000 train (10,000 positive), 5,000 validation (2,500 positive), and 25,000 test (12,500 positive). The training-only 33.3% and 66.7% length cutoffs are 138 and 233 cleaned, untruncated words. The balanced 100-record training smoke check passed. See `results/e0/split_summary.csv` for counts, positive fractions, and length statistics in every split and length group.

Exact cleaned-text overlap occurs across splits: 26 duplicate groups between train and validation, 103 between train and test, and 20 between validation and test. The train/test groups involve 123 test review IDs. The normalization-based candidate audit also ignores case and punctuation; it is not a full fuzzy similarity search. These are properties of the official examples and may affect interpretation of later held-out performance. E1 should keep the official test intact for its primary report and additionally report a sensitivity analysis that excludes test reviews whose cleaned text exactly matches a training review. No test review will be used for tuning.

## Reproduce E1

Run these from the repository root after E0. The four scripts must run in this order.

```bash
python scripts/run_e1_tfidf_lr.py
python scripts/run_e1_rnn.py lstm
python scripts/run_e1_rnn.py gru
python scripts/run_e1_report.py
```

On a laptop CPU, TF-IDF + LR takes under a minute, the LSTM about 41 minutes, and the GRU about 28 minutes.

**Model settings:**

- **TF-IDF + LR:** unigrams and bigrams, `min_df=2`, at most 200,000 features, and sublinear TF. C was selected from 0.25 to 64 by validation Macro F1.
- **LSTM and GRU:** the same one-layer bidirectional model, differing only in the recurrent layer. Each uses a 30,000-word vocabulary built from training reviews only, a 128-dimensional embedding and hidden state, dropout 0.3, Adam with learning rate 0.001, batch size 64, and gradient clipping at 1.0. Inputs are truncated to the first 256 tokens. Training runs for at most 8 epochs, with early stopping after 2 epochs without improvement. The best epoch is chosen by validation Macro F1. The seed is 42.

| E1 output | Location |
| --- | --- |
| Selected settings, validation score, and training time per model | `results/e1/<model>/info.json` |
| Validation and test predictions with probabilities | `results/e1/<model>/predictions_*.csv` |
| TF-IDF C search and RNN per-epoch log | `results/e1/tfidf_lr/c_search.csv`, `results/e1/<rnn>/training_log.csv` |
| Accuracy, Macro F1, support, and confusion counts per length group | `results/e1/test_scores.csv` |
| Paired bootstrap 95% intervals for model differences | `results/e1/bootstrap_differences.csv` |
| Same two tables after removing duplicate test reviews | `results/e1/*_without_duplicates.csv` |
| Macro F1 by length group plot | `results/e1/macro_f1_by_length.png` |
| Console logs | `results/e1/logs/` |

## E1 results

These are test Macro F1 scores on the full official test set. Test reviews number 8,563 short (≤ 138 words), 8,535 medium, and 7,902 long (> 233 words).

| Model | All | Short | Medium | Long |
| --- | --- | --- | --- | --- |
| TF-IDF + LR (C = 64) | 0.9015 | 0.9044 | 0.9013 | 0.8985 |
| LSTM (best epoch 7) | 0.8646 | 0.8891 | 0.8816 | 0.8193 |
| GRU (best epoch 8) | 0.8643 | 0.8875 | 0.8778 | 0.8238 |

- **TF-IDF + LR is ahead of both recurrent models in every length group.** Its lead is about 0.015 to 0.017 on short reviews and about 0.075 to 0.079 on long reviews. None of the paired bootstrap 95% intervals (1,000 resamples) for these differences include 0.
- **LSTM and GRU are not distinguishable.** Their overall difference is +0.0003, with an interval of [−0.0034, +0.0039]. Every group-level interval includes 0.
- **Both recurrent models drop about 0.06 to 0.07 from short to long reviews; TF-IDF + LR drops about 0.006.** 28.2% of test reviews are longer than the 256-token limit, so truncation may contribute to this drop. E2 tests this directly. E1 alone does not establish the cause.
- **Removing duplicates does not change these conclusions.** The sensitivity analysis removes the 123 test reviews whose cleaned text exactly matches a training or validation review. Every Macro F1 score then changes by less than 0.001.

## Reproduce E2

Run this from the repository root after E0:

```powershell
py -3.12 scripts/run_e2.py --config configs/truncation.yaml
py -3.12 -m pytest -q
```

The script runs all six conditions and skips a completed condition only when its saved configuration, vocabulary hash, source hash, and device match. Use `--only lstm_128` (or another model/limit pair) to resume one condition. Add `--retrain` to rerun selected conditions even when matching outputs exist; the complete rerun used `py -3.12 -u scripts/run_e2.py --retrain`. The default device is CUDA when available, otherwise CPU; `--device cpu` selects CPU explicitly. The six E2 conditions use the same E1 model settings and seed 42, but each selects its own best epoch using validation Macro F1. No configuration was selected using the test scores. Token limits keep the beginning of each review.

| E2 output | Location |
| --- | --- |
| Config snapshot, shared train-only vocabulary, truncation fractions | `results/e2/` |
| Per-condition checkpoint, training log, run metadata, validation/test predictions | `results/e2/<model>_<limit>/` |
| Group-level scores and figure | `results/e2/test_scores.csv`, `results/e2/macro_f1_by_length_and_limit.png` |

The `.pt` checkpoints are saved locally but excluded from Git because of their size. The tracked predictions, vocabulary, training logs, configuration, and script allow the tables and figure to be regenerated; retraining is needed to recreate checkpoints on another machine.

## E2 results

These are test Macro F1 scores from the six matched RTX 4070 runs. Each row evaluates the same 25,000 official test reviews; the length groups use the fixed E0 training-only cutoffs.

| Model | Max tokens | All | Short | Medium | Long | Train time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | 128 | 0.8270 | 0.8750 | 0.8343 | 0.7668 | 119.5 |
| LSTM | 256 | 0.8502 | 0.8701 | 0.8663 | 0.8109 | 238.0 |
| LSTM | 512 | 0.8563 | 0.8653 | 0.8602 | 0.8420 | 384.0 |
| GRU | 128 | 0.8308 | 0.8786 | 0.8396 | 0.7690 | 121.7 |
| GRU | 256 | 0.8701 | 0.8936 | 0.8842 | 0.8292 | 232.1 |
| GRU | 512 | 0.8754 | 0.8875 | 0.8784 | 0.8584 | 431.3 |

The fraction of test reviews exceeding the token limit is 74.13% at 128, 28.21% at 256, and 7.23% at 512. In the long group the corresponding fractions are 100%, 89.21%, and 22.87%. In these runs, both models have higher long-review Macro F1 with more context; short and medium reviews do not improve monotonically. These single-seed results do not establish that truncation alone caused the differences.

The six conditions were rerun on 2026-12-03 with `--retrain`. Their predictions and scores matched the earlier saved runs, while elapsed training times differed. All 24 overall/group Macro F1 values were independently recomputed from the saved predictions; validation and test rows, labels, and length groups were also checked against the fixed processed splits. The table above reports the rerun times.

## Planned experiment order

1. **E0 - Data audit and smoke test:** Load the dataset, save split indices and summaries, verify labels and length groups, inspect duplicates, and run a 100-record smoke test.
2. **E1 - Primary comparison:** Train TF-IDF + Logistic Regression, then LSTM and GRU. The recurrent models use a 256-token limit. Report overall and group-level Accuracy, positive-class F1, Macro F1, confusion matrices, supports, paired bootstrap confidence intervals for model differences, predictions, probabilities, and runtime.
3. **E2 - Input truncation (completed):** Train LSTM and GRU separately with 128, 256, and 512 token limits under a matched budget; report truncation fractions and group-level Macro F1.
4. **E3 - Error analysis:** Have team members review a stratified sample of held-out errors and distinguish their annotations from dataset labels.

## Team workflow

There are three human team members. Names, responsibilities, and actual contributions will be entered in [WORK_LOG.md](WORK_LOG.md) after the team agrees on them. Possible workstreams are data and leakage checks, baseline and evaluation, and recurrent models and analysis. Each result must be traceable to a saved command, configuration, and output. All LLM assistance and human verification will be recorded in the work log.

## Repository map

| Path | Purpose |
| --- | --- |
| `configs/base.yaml` | E0 source, split, and length protocol; model settings will be expanded later. |
| `src/data.py` | E0 source loading, cleaning, splitting, and audit helpers. |
| `src/metrics.py` | Accuracy, Macro F1, confusion counts, and the paired bootstrap, written with NumPy. |
| `src/rnn.py` | Tokenizer, training-only vocabulary, and the shared LSTM/GRU classifier. |
| `scripts/run_data_audit.py` | Reproducible E0 entry point. |
| `scripts/run_e1_*.py` | E1 training scripts and the combined report. |
| `scripts/run_e2.py`, `src/truncation.py` | Matched E2 training, truncation fractions, and report. |
| `tests/test_data.py` | Tests for split, cleaning, grouping, IDs, and duplicate warnings. |
| `tests/test_e1.py` | Tests for the E1 metrics, tokenizer, vocabulary, and model. |
| `tests/test_e2.py` | Tests for E2 truncation fractions, head retention, and matched reviews. |
| `data/` | Local dataset and split artifacts; raw data is not tracked by Git. |
| `results/` | Generated metrics, predictions, figures, and logs. |
| `WORK_LOG.md` | Human contributions, LLM use, and verification. |

## Environment setup

The initial dependency pins reflect the available Python 3.12 environment. A dedicated environment is recommended:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The E0 command performs data preparation and auditing only. E1 and E2 training commands are listed above.

## Decisions and deviations

- The proposal allows Python 3.10 or newer; this initial setup targets Python 3.12 because its required libraries are available in the current environment. Compatibility with 3.10 has not been verified.
- At the team's request, the project is being rebuilt one step at a time. E0, E1, and E2 have been run locally; E3 has not. E1 results are pending human review.
- **E2 hardware and comparison:** E2 retrained its own 256-token models on the same RTX 4070 as its 128- and 512-token conditions. These test scores differ from the E1 256-token CPU runs. Compare E2 token limits using the matched E2 runs; do not compare E1 CPU runtime directly with E2 GPU runtime. GPU training may vary across hardware despite a fixed seed.
- **E2 model settings:** The E2 comparison deliberately holds the implemented E1 bidirectional architecture, Adam optimizer, dropout, and eight-epoch budget fixed while changing only the token limit. These settings differ from some defaults in the original proposal; the results should be interpreted as a comparison within this implemented architecture.
- **E1 metrics:** the E1 plan listed positive-class F1, but E1 reports only Accuracy, Macro F1, support, and confusion counts (TN, FP, FN, TP). haolingyue made this choice. Positive-class F1 can still be computed from the saved confusion counts.
- **E1 C grid:** the first C grid ran from 0.25 to 16, and its best value was 16, at the edge. The grid was extended to 32 and 64, and 64 was selected, again at the edge. Validation Macro F1 changes by only 0.0008 between C = 8 (0.9004) and C = 64 (0.9012).
- **E1 GRU training budget:** both recurrent models had the same budget of at most 8 epochs. The GRU's best validation epoch was the last one, so it may be under-trained relative to this budget. The LSTM peaked at epoch 7.
- **E1 hardware:** recurrent models were trained on CPU. On the development Mac, Apple MPS was about 2x slower for this model.
- **E1 duplicate sensitivity analysis:** the E0 note proposed excluding test reviews that match a training review. E1 also excludes matches with validation reviews, because validation was used to select C and the best epoch. This removes 123 test reviews: 103 that match training and 20 that match validation only. The primary report still uses all 25,000 official test reviews.
- The proposal specified Hugging Face `stanfordnlp/imdb` as the download route. Direct access to `huggingface.co` was reset and its row API returned HTTP 429 after part of the train split. A team member then approved using the original Stanford archive. E0 uses its deterministic filename order. The split indices in this repository refer to that order, not the Hugging Face viewer's row order. Full equality of the two freshly downloaded copies was not retested in this step.
- The proposal's model and reporting settings remain the target. Any later changes to sample counts, seeds, preprocessing, model budgets, or evaluation will be recorded here before results are interpreted.
