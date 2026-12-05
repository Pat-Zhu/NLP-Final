# E2 helper functions


def truncation_rows(split, token_lists, groups, limit):
    # % of reviews longer than the limit, per length group
    rows = []
    for group in ["all", "short", "medium", "long"]:
        if group == "all":
            lengths = [len(tokens) for tokens in token_lists]
        else:
            lengths = [len(tokens) for tokens, g in zip(token_lists, groups) if g == group]
        n = len(lengths)
        cut = sum(length > limit for length in lengths)  # exactly `limit` tokens is not cut
        rows.append({
            "split": split,
            "length_group": group,
            "max_tokens": limit,
            "n": n,
            "truncated_n": cut,
            "truncated_fraction": cut / n if n else 0.0,
        })
    return rows


def check_matched_predictions(reference, candidate):
    # all runs must have the same reviews in the same order
    if len(reference) != len(candidate):
        raise ValueError("Prediction files have different review counts")
    for column in ["review_id", "label", "length_group"]:
        if reference[column].tolist() != candidate[column].tolist():
            raise ValueError(f"Prediction files disagree on {column}")
    # each review should only be there once
    if reference["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs in predictions")
