# Work Log and LLM Disclosure

This log records work that has actually happened. Proposed responsibilities are not contributions.

## Human team members

| Member | Name | Agreed responsibility | Verified contribution |
| --- | --- | --- | --- |
| 1 | Pat-Zhu | Project direction, source decisions, E0 code maintenance, and review | Provided the proposal and project instructions; selected the Stanford source; updated the formatting of `src/data.py`; reviewed the current project files and E0 results. |
| 2 | haolingyue | E1 models and evaluation, and code review | Directed E1: chose the TF-IDF + Logistic Regression, LSTM, and GRU models, set the code style and the reported metrics, and chose the duplicate sensitivity check; reviewed the E1, E2, and E3 code and results. |
| 3 | Parautilitarian | E3 error analysis | Built the E3 error cells and sampler in `src/errors.py` and `scripts/run_e3.py`; read the 48 sampled reviews and filled the annotation columns. |

## Activity

| Date | Contributor or tool | Work performed | Human verification |
| --- | --- | --- | --- |
| 2026-11-30 | Pat-Zhu | Provided the IMDb project proposal, set the project scope and language requirements, and directed a fresh, step-by-step start with E0 first. | Recorded in the project instructions. |
| 2026-11-30 | Pat-Zhu | Chose the original Stanford dataset after the Hugging Face download was rate-limited and authorized publication under the repository owner's Git identity. | Recorded in the project instructions. |
| 2026-12-01 | Pat-Zhu | Took ownership of the current E0 code, reformatted `src/data.py`, and reviewed all current project files and E0 results. | Reviewed by Pat-Zhu; comparison with the previous code version shows formatting changes and no logic changes. |
| 2026-12-01 | haolingyue | Started and directed E1: chose the TF-IDF + Logistic Regression, LSTM, and GRU models; set the code style; cut the reported metrics down to accuracy, Macro F1, and confusion counts, computed by hand instead of with `sklearn.metrics`; chose to keep the full official test set as the primary result and to treat duplicates as a sensitivity check. | Reviewed by haolingyue on 2026-12-04 (see below). |
| 2026-12-03 | Pat-Zhu | Requested and directed the matched E2 input-limit experiment for LSTM and GRU at 128, 256, and 512 tokens. | Six conditions ran on the same GPU; 15 automated tests and independent prediction/metric checks passed. |
| 2026-12-03 | Pat-Zhu | Wrote the current `scripts/run_e2.py` training and reporting flow and requested a complete E2 rerun. Codex helped fix the CLI, safe resume checks, and report generation from saved predictions, then ran the six conditions. | Fifteen tests passed. All six validation and test prediction files matched the fixed splits; all 24 overall/group Macro F1 values were independently recomputed. The rerun scores matched the earlier results. |
| 2026-12-04 | Parautilitarian | Built the E3 sampler in `src/errors.py` and `scripts/run_e3.py`, assigned exclusive error cells on the saved E1 TF-IDF and E2 RNN test predictions, and wrote a 48-review sheet. | The sheet was generated from the saved predictions. |
| 2026-12-04 | Parautilitarian | Read the 48 sampled reviews and filled `agrees_with_dataset_label`, `error_reason`, and `notes` in `results/e3/annotation_sheet.csv`. Reviewer id is `Parautilitarian`. Dataset labels were not edited. | The other team members have not repeated this reading. The sampler now refuses to overwrite the sheet unless `--force` is passed. |
| 2026-12-04 | haolingyue | Reviewed the E1 code (`scripts/run_e1_*.py`, `src/rnn.py`, `src/metrics.py`) and the E1 results. | E1 code review completed by haolingyue. |
| 2026-12-04 | haolingyue | Reviewed the E2 code (`scripts/run_e2.py`, `src/truncation.py`) and the E3 code (`src/errors.py`, `scripts/run_e3.py`), and checked the README's E3 numbers against the saved results. | E2 and E3 code review completed by haolingyue. The E3 cell counts, sample sizes, and annotation counts in the README match the saved files. |

## LLM use

The initial E0 setup, code, tests, and audit involved LLM assistance. Pat-Zhu directed the work, now maintains the code, and reviewed all current code, tests, documentation, and E0 results. Record later LLM assistance and its review in this log.

haolingyue directed E1 and is responsible for it. An LLM was used to help debug the E1 code and organize it into a clearer structure. haolingyue reviewed the code and results on 2026-12-04.

Pat-Zhu completed and is responsible for E2 using Codex as a coding tool. Pat-Zhu wrote the current E2 runner; Codex helped correct its entry point and resume behavior and assisted with the E2 tests and six model runs. The scores and figure were checked against saved predictions, and all conditions used the same official test IDs.

Parautilitarian built the E3 sample and filled the review columns on 2026-12-04. The reviewer id on all 48 rows is `Parautilitarian`. Dataset labels were not edited. The other team members have not repeated that reading.
