# Work Log and LLM Disclosure

This log records work that has actually happened. Proposed responsibilities are not contributions.

## Human team members

| Member | Name | Agreed responsibility | Verified contribution |
| --- | --- | --- | --- |
| 1 | Pat-Zhu | Project direction, source decisions, E0 code maintenance, and review | Provided the proposal and project instructions; selected the Stanford source; updated the formatting of `src/data.py`; reviewed the current project files and E0 results. |
| 2 | To be entered by the team | Pending | Pending |
| 3 | To be entered by the team | Pending | Pending |

## Activity

| Date | Contributor or tool | Work performed | Human verification |
| --- | --- | --- | --- |
| 2026-11-30 | Pat-Zhu | Provided the IMDb project proposal, set the project scope and language requirements, and directed a fresh, step-by-step start with E0 first. | Recorded in the project instructions. |
| 2026-11-30 | Pat-Zhu | Chose the original Stanford dataset after the Hugging Face download was rate-limited and authorized publication under the repository owner's Git identity. | Recorded in the project instructions. |
| 2026-12-01 | Pat-Zhu | Took ownership of the current E0 code, reformatted `src/data.py`, and reviewed all current project files and E0 results. | Reviewed by Pat-Zhu; comparison with the previous code version shows formatting changes and no logic changes. |
| 2026-12-01 | haolingyue | Started and directed E1: chose the TF-IDF + Logistic Regression, LSTM, and GRU models; set the code style; cut the reported metrics down to accuracy, Macro F1, and confusion counts, computed by hand instead of with `sklearn.metrics`; chose to keep the full official test set as the primary result and to treat duplicates as a sensitivity check. | Pending: the E1 code has not yet been reviewed line by line. |
| 2026-12-03 | Pat-Zhu | Requested and directed the matched E2 input-limit experiment for LSTM and GRU at 128, 256, and 512 tokens. | Six conditions ran on the same GPU; 15 automated tests and independent prediction/metric checks passed. |

## LLM use

The initial E0 setup, code, tests, and audit involved LLM assistance. Pat-Zhu directed the work, now maintains the code, and reviewed all current code, tests, documentation, and E0 results. Record later LLM assistance and its review in this log.

E1 is still in process. Details will be recorded after team review.

E2 code, tests, training, and report preparation involved LLM assistance under Pat-Zhu's direction. The generated scores and figure were checked against saved predictions; all conditions used the same official test IDs. Pat-Zhu's review of the E2 outputs is part of the team workflow.
