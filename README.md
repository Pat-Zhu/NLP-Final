# IMDb Review Length and Sentiment Classification

We compare TF-IDF + Logistic Regression, LSTM, and GRU sentiment classifiers on short, medium, and long IMDb reviews, test how the RNNs change with 128 / 256 / 512 input tokens, and read a sample of the errors by hand.

Main finding: TF-IDF + LR is the best model in every length group. The RNNs lose 6–7 points of Macro F1 on long reviews. A longer token limit recovers part of that loss (mostly reviews whose verdict comes late), but the best RNN is still below TF-IDF. The errors that remain are mostly mixed sentiment, negation/contrast, and plot summaries.

## How to run

Python 3.12. Run everything from the repo root, in this order:

```bash
python -m pip install -r requirements.txt
python -m pytest -q

python scripts/run_data_audit.py      # E0: download data, split, audit (~1 min)
python scripts/run_e1_tfidf_lr.py     # E1: TF-IDF + LR (<1 min)
python scripts/run_e1_rnn.py lstm     # E1: LSTM (~41 min on a laptop CPU)
python scripts/run_e1_rnn.py gru      # E1: GRU (~28 min on a laptop CPU)
python scripts/run_e1_report.py       # E1: scores, bootstrap, plot
python scripts/run_e2.py              # E2: 6 runs (~25 min on an RTX 4070)
python scripts/run_e3.py              # E3: error cells + annotation sample
```

- `python scripts/run_e2.py report` rebuilds the E2 tables and figure from the saved predictions without training (no GPU needed).
- `run_e3.py` will not overwrite `results/e3/annotation_sheet.csv` once it has notes, unless `--force` is passed.
- All settings are constants at the top of each script. The seed is 42 everywhere.
- Review text and model checkpoints (`*.pt`) stay local and are not in Git. Predictions, logs, and scores are in `results/`.

## Data

- **Source:** the original [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (labeled 25,000 train / 25,000 test). The proposal named the Hugging Face copy `stanfordnlp/imdb`, but its API returned HTTP 429 during the download, so the team switched to the original archive. Files are sorted by name before numbering, so the split indices refer to that order.
- **Splits:** 20,000 train / 5,000 validation, stratified from the official train set. The official 25,000 test reviews are kept as they are. All splits are 50% positive. Test data is never used for model selection.
- **Cleaning and length:** `<br />` tags and extra whitespace are removed. Length is the number of words in the full cleaned review. The cutoffs come from the training set only: short ≤ 138 words, medium 139–233, long > 233. The test set has 8,563 short, 8,535 medium, and 7,902 long reviews.
- **Duplicates:** some identical reviews appear in more than one split (26 train/validation groups, 103 train/test, 20 validation/test). They are kept. E1 also reports scores without the 123 affected test reviews.

## Models

- **TF-IDF + LR:** unigrams and bigrams, `min_df=2`, at most 200,000 features, sublinear TF. C is chosen from 0.25–64 by validation Macro F1.
- **LSTM / GRU:** the same one-layer bidirectional model, with only the recurrent layer changed. 30,000-word vocabulary built from training data only, embedding and hidden size 128, dropout 0.3, Adam (lr 0.001), batch size 64, gradient clipping at 1.0. Up to 8 epochs, early stopping after 2 epochs without improvement. The best epoch is chosen by validation Macro F1. E1 keeps the first 256 tokens. E2 uses 128, 256, and 512.

Metrics are accuracy, Macro F1, and confusion counts, written by hand in `src/metrics.py`. Model differences get paired bootstrap 95% intervals (1,000 resamples).

## Results

### E1: model comparison (test Macro F1, 256 tokens for the RNNs, CPU)

| Model | All | Short | Medium | Long |
| --- | --- | --- | --- | --- |
| TF-IDF + LR (C = 64) | 0.9015 | 0.9044 | 0.9013 | 0.8985 |
| LSTM (best epoch 7) | 0.8646 | 0.8891 | 0.8816 | 0.8193 |
| GRU (best epoch 8) | 0.8643 | 0.8875 | 0.8778 | 0.8238 |

- TF-IDF + LR is ahead of both RNNs in every group: by about 0.015–0.017 on short reviews and 0.075–0.079 on long ones. No bootstrap interval includes 0.
- LSTM and GRU can't be told apart (overall difference +0.0003, interval [−0.0034, +0.0039]).
- The RNNs drop 0.06–0.07 from short to long reviews, while TF-IDF drops only about 0.006. 28.2% of test reviews are longer than 256 tokens, which E2 looks at.
- Removing the 123 duplicated test reviews changes every score by less than 0.001.

### E2: token limit (test Macro F1, RTX 4070)

| Model | Max tokens | All | Short | Medium | Long | Train time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | 128 | 0.8270 | 0.8750 | 0.8343 | 0.7668 | 119.5 |
| LSTM | 256 | 0.8502 | 0.8701 | 0.8663 | 0.8109 | 238.0 |
| LSTM | 512 | 0.8563 | 0.8653 | 0.8602 | 0.8420 | 384.0 |
| GRU | 128 | 0.8308 | 0.8786 | 0.8396 | 0.7690 | 121.7 |
| GRU | 256 | 0.8701 | 0.8936 | 0.8842 | 0.8292 | 232.1 |
| GRU | 512 | 0.8754 | 0.8875 | 0.8784 | 0.8584 | 431.3 |

- The share of test reviews that get cut is 74.1% at 128 tokens, 28.2% at 256, and 7.2% at 512. For long reviews it is 100%, 89.2%, and 22.9%.
- Long-review Macro F1 rises with more tokens for both models. Short and medium reviews do not improve steadily. The best long-review score (GRU-512, 0.858) is still below TF-IDF (0.898).

### E3: error analysis

Every test review is put in one error cell (the first matching rule wins). We then sampled 48 reviews and read them by hand. TF-IDF predictions come from E1 and the RNN predictions from E2.

| Cell | Test reviews | Sampled | Rule |
| --- | ---: | ---: | --- |
| truncation_recovered | 637 | 12 | Long, > 256 tokens, GRU-256 wrong, GRU-512 right |
| still_truncated_and_wrong | 374 | 8 | Long, > 512 tokens, GRU-512 wrong |
| wrong_without_truncation | 43 | 8 | Long, ≤ 256 tokens, GRU-256 wrong, TF-IDF right |
| both_wrong | 357 | 8 | Long, ≤ 512 tokens, GRU-512 and TF-IDF wrong |
| tfidf_only | 208 | 6 | Long, TF-IDF wrong, GRU-512 right (not already in truncation_recovered) |
| short_hurt_by_context | 327 | 6 | Short, GRU-128 right, GRU-512 wrong |
| other | 23,054 | 0 | None of the above |

Parautilitarian filled in `agrees_with_dataset_label`, `error_reason`, and `notes` for all 48 reviews in `results/e3/annotation_sheet.csv`. Dataset labels were not changed. The reviewer agreed with the label on 42 reviews, was unsure on 4, and disagreed on 2 (`test:16099`, `test:23361`; both are labeled positive but read as negative).

| Error reason | Reviews |
| --- | ---: |
| negation_or_contrast | 15 |
| mixed_or_sarcasm | 13 |
| opinion_in_dropped_suffix | 9 |
| other | 6 |
| plot_without_clear_opinion | 3 |
| dataset_label_looks_wrong | 2 |

- **truncation_recovered:** in 8 of 12 reviews the verdict comes after token 256 (e.g. early praise, then "do not rent" at the end). GRU-512 sees it and GRU-256 does not. This is the E2 gain on long reviews.
- **still_truncated_and_wrong:** only 1 of 8 has its verdict past token 512. Most of the rest are plot summaries, positive reviews written in horror or dark-comedy language, or a label that does not match the ending. One has its verdict in the first sentences and GRU-512 still misses it.
- **wrong_without_truncation:** nothing was cut off. Most of these praise something and then reject it, or are mixed. TF-IDF still sees the negative words, while the GRU follows the positive part.
- **both_wrong:** 6 of 8 are mixed reviews and 2 turn on negation, so this is not a length problem.
- **tfidf_only:** half of these condemn the film while praising something else (the book, another movie). TF-IDF misses this contrast.
- **short_hurt_by_context:** 4 of 6 are contrast or negation, and several are under 128 tokens, so nothing was cut. More context alone can flip a correct short-review prediction.

In short, a longer limit fixes long reviews whose verdict was cut off, but it does not make the RNNs better than TF-IDF. What remains is mostly mixed sentiment, negation, and plot summary.

## Notes and limitations

- Every result comes from a single seed (42).
- The E1 RNNs ran on a CPU and the E2 runs on an RTX 4070. Compare token limits only within E2 (E2's 256-token runs differ from E1's), and don't compare runtimes across the two. GPU results can vary slightly between different hardware.
- The best C (64) is at the edge of the search grid, but validation Macro F1 changes by only 0.0008 between C = 8 and C = 64.
- The GRU's best epoch was the last one (8), so it may be slightly under-trained. The LSTM peaked at epoch 7.
- The duplicate check in E1 removes test reviews that match train *or* validation, because validation was used for model selection.
- The E3 reading was done by one team member. Another reader could disagree, especially on the 4 unsure reviews.

## Files

| Path | Contents |
| --- | --- |
| `src/` | Data helpers (`data.py`), metrics (`metrics.py`), tokenizer and RNN (`rnn.py`), E2/E3 helpers (`truncation.py`, `errors.py`) |
| `scripts/` | One script per experiment step (see How to run) |
| `tests/` | Tests for E0–E3 |
| `results/e0`–`e3/` | Audit and split summary, predictions, training logs, score tables, figures, annotation sheet |
| `proposal.md` | Original project proposal |
