"""E2 helpers for length-specific truncation and matched review checks."""

from __future__ import annotations


def truncation_rows(
    split: str, token_lists: list[list[str]], groups: list[str], limit: int
) -> list[dict]:
    if len(token_lists) != len(groups) or limit < 1:
        raise ValueError("Token lists, groups, and token limit are inconsistent")
    # Keep E0's word-count groups, and use RNN tokens to decide whether a review is cut.
    reviews = list(zip(map(len, token_lists), groups, strict=True))
    rows = []
    for group in ("all", "short", "medium", "long"):
        count = 0
        truncated = 0
        for token_count, review_group in reviews:
            if group != "all" and group != review_group:
                continue
            count += 1
            if token_count > limit:
                truncated += 1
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
    for column in columns:
        if reference[column].tolist() != candidate[column].tolist():
            raise ValueError(f"Prediction files disagree on {column}")
    review_ids = reference["review_id"]
    if len(review_ids) != len(set(review_ids)):
        raise ValueError("Duplicate review IDs in predictions")
