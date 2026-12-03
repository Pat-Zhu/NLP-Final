"""E2 helpers for length-specific truncation and matched review checks."""

from __future__ import annotations

def truncation_rows(split: str, token_lists: list[list[str]], groups: list[str], limit: int) -> list[dict]:
    if len(token_lists) != len(groups) or limit < 1:
        raise ValueError("Token lists, groups, and token limit are inconsistent")
    rows = []
    for group in ("all", "short", "medium", "long"):
        lengths = [len(tokens) for tokens, item_group in zip(token_lists, groups, strict=True)
                   if group == "all" or item_group == group]
        count = len(lengths)
        truncated = sum(length > limit for length in lengths)
        rows.append({"split": split, "length_group": group, "max_tokens": limit,
                     "n": count, "truncated_n": truncated,
                     "truncated_fraction": truncated / count if count else 0.0})
    return rows


def check_matched_predictions(reference, candidate) -> None:
    """Require identical review order, true labels, and length groups."""
    columns = ("review_id", "label", "length_group")
    if len(reference) != len(candidate):
        raise ValueError("Prediction files have different review counts")
    for column in columns:
        if reference[column].tolist() != candidate[column].tolist():
            raise ValueError(f"Prediction files disagree on {column}")
    if len(reference) != len(set(reference["review_id"])):
        raise ValueError("Duplicate review IDs in predictions")
