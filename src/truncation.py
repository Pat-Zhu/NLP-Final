"""E2 helpers for length-specific truncation and matched review checks."""

from __future__ import annotations

from collections import Counter


def truncation_rows(
    split: str, token_lists: list[list[str]], groups: list[str], limit: int
) -> list[dict]:
    if len(token_lists) != len(groups) or limit < 1:
        raise ValueError("Token lists, groups, and token limit are inconsistent")
    # E0 assigns the groups using full-review word counts. Truncation uses the
    # RNN tokenizer, which can count the same review differently.
    group_counts = Counter(groups)
    cut_counts = Counter()
    for tokens, group in zip(token_lists, groups, strict=True):
        # A review exactly at the limit keeps all of its tokens.
        if len(tokens) > limit:
            cut_counts[group] += 1

    # The "all" row includes every review. A group with no reviews has a
    # truncation fraction of zero so the report still has a row for that group.
    rows = []
    for group in ("all", "short", "medium", "long"):
        count = len(token_lists) if group == "all" else group_counts[group]
        truncated = sum(cut_counts.values()) if group == "all" else cut_counts[group]
        rows.append(
            {
                "split": split,
                "length_group": group,
                "max_tokens": limit,
                "n": count,
                "truncated_n": truncated,
                "truncated_fraction": truncated / count if count else 0.0,
            }
        )
    return rows


def check_matched_predictions(reference, candidate) -> None:
    """Require identical review order, true labels, and length groups."""
    columns = ("review_id", "label", "length_group")
    if len(reference) != len(candidate):
        raise ValueError("Prediction files have different review counts")
    # Compare in row order so predictions can be matched by position across runs.
    for column in columns:
        if reference[column].tolist() != candidate[column].tolist():
            raise ValueError(f"Prediction files disagree on {column}")
    review_ids = reference["review_id"]
    if len(review_ids) != len(set(review_ids)):
        raise ValueError("Duplicate review IDs in predictions")
