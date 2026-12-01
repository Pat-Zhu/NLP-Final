# IMDb Review Length and Sentiment Classification

This three-person NLP project will examine how review length relates to the performance of TF-IDF with Logistic Regression, LSTM, and GRU sentiment classifiers. The primary question is whether their relative performance differs across short, medium, and long IMDb reviews. A secondary experiment will compare recurrent models with 128, 256, and 512 token input limits. We will report measured results only after running the experiments.

## Current status

**Step 2 (2026-11-30):** E0 data pipeline and audit completed locally. The official labeled splits were read from a freshly downloaded Stanford archive. The resulting train/validation/test partitions contain 20,000/5,000/25,000 reviews. Six E0 tests pass. No classifier has been trained; the next step is the TF-IDF + Logistic Regression baseline.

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

## Planned experiment order

1. **E0 - Data audit and smoke test:** Load the dataset, save split indices and summaries, verify labels and length groups, inspect duplicates, and run a 100-record smoke test.
2. **E1 - Primary comparison:** Train TF-IDF + Logistic Regression, then LSTM and GRU. The recurrent models use a 256-token limit. Report overall and group-level Accuracy, positive-class F1, Macro F1, confusion matrices, supports, paired bootstrap confidence intervals for model differences, predictions, probabilities, and runtime.
3. **E2 - Input truncation:** Train LSTM and GRU separately with 128, 256, and 512 token limits under a matched budget; report truncation fractions and group-level Macro F1.
4. **E3 - Error analysis:** Have team members review a stratified sample of held-out errors and distinguish their annotations from dataset labels.

## Team workflow

There are three human team members. Names, responsibilities, and actual contributions will be entered in [WORK_LOG.md](WORK_LOG.md) after the team agrees on them. Possible workstreams are data and leakage checks, baseline and evaluation, and recurrent models and analysis. Each result must be traceable to a saved command, configuration, and output. All LLM assistance and human verification will be recorded in the work log.

## Repository map

| Path | Purpose |
| --- | --- |
| `configs/base.yaml` | E0 source, split, and length protocol; model settings will be expanded later. |
| `src/data.py` | E0 source loading, cleaning, splitting, and audit helpers. |
| `scripts/run_data_audit.py` | Reproducible E0 entry point. |
| `tests/test_data.py` | Tests for split, cleaning, grouping, IDs, and duplicate warnings. |
| `data/` | Local dataset and split artifacts; raw data is not tracked by Git. |
| `results/` | Generated metrics, predictions, figures, and logs. |
| `WORK_LOG.md` | Human contributions, LLM use, and verification. |

## Environment setup

The initial dependency pins reflect the available Python 3.12 environment. A dedicated environment is recommended:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The E0 command above performs data preparation and auditing only. No training command is available yet.

## Decisions and deviations

- The proposal allows Python 3.10 or newer; this initial setup targets Python 3.12 because its required libraries are available in the current environment. Compatibility with 3.10 has not been verified.
- At the team's request, the project is being rebuilt one step at a time. E0 is complete locally; E1-E3 are not. No model performance result is claimed.
- The proposal specified Hugging Face `stanfordnlp/imdb` as the download route. Direct access to `huggingface.co` was reset and its row API returned HTTP 429 after part of the train split. A team member then approved using the original Stanford archive. E0 uses its deterministic filename order. The split indices in this repository refer to that order, not the Hugging Face viewer's row order. Full equality of the two freshly downloaded copies was not retested in this step.
- The proposal's model and reporting settings remain the target. Any later changes to sample counts, seeds, preprocessing, model budgets, or evaluation will be recorded here before results are interpreted.
