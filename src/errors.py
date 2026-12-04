"""E3 helpers for exclusive error cells and the annotation sample."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.truncation import check_matched_predictions

PREFIX_TOKENS = 256
LONG_TOKEN_LIMIT = 512

CELL_ORDER = (
    "truncation_recovered",
    "still_truncated_and_wrong",
    "wrong_without_truncation",
    "both_wrong",
    "tfidf_only",
    "short_hurt_by_context",
)

CELL_RULES = {
    "truncation_recovered": (
        "long review, more than 256 tokens, GRU-256 wrong, GRU-512 right"
    ),
    "still_truncated_and_wrong": (
        "long review, more than 512 tokens, GRU-512 wrong"
    ),
    "wrong_without_truncation": (
        "long review, 256 tokens or fewer, GRU-256 wrong, TF-IDF right"
    ),
    "both_wrong": (
        "long review, 512 tokens or fewer, GRU-512 wrong and TF-IDF wrong"
    ),
    "tfidf_only": (
        "long review, TF-IDF wrong and GRU-512 right, "
        "excluding reviews already counted as truncation_recovered"
    ),
    "short_hurt_by_context": "short review, GRU-128 right and GRU-512 wrong",
    "other": "test review that matches none of the six annotation cells",
}

MODEL_NAMES = ("tfidf", "lstm_256", "lstm_512", "gru_128", "gru_256", "gru_512")

ANNOTATION_COLUMNS = (
    "reviewer",
    "agrees_with_dataset_label",
    "error_reason",
    "notes",
)

SAMPLE_COLUMNS = (
    "review_id",
    "cell",
    "length_group",
    "label",
    "word_count",
    "token_count",
    "truncated_at_256",
    "truncated_at_512",
    "tfidf_prob",
    "tfidf_pred",
    "lstm_256_prob",
    "lstm_256_pred",
    "lstm_512_prob",
    "lstm_512_pred",
    "gru_128_prob",
    "gru_128_pred",
    "gru_256_prob",
    "gru_256_pred",
    "gru_512_prob",
    "gru_512_pred",
    "text_clean",
    "prefix_256",
    "dropped_suffix",
)


def prefix_and_suffix(tokens: list[str], limit: int = PREFIX_TOKENS) -> tuple[str, str]:
    """Return the head the 256-token models kept and the tail they never saw."""
    if limit < 1:
        raise ValueError("Token prefix must be at least one token")
    return " ".join(tokens[:limit]), " ".join(tokens[limit:])


def assign_cell(
    length_group: str,
    token_count: int,
    label: int,
    tfidf_pred: int,
    gru128_pred: int,
    gru256_pred: int,
    gru512_pred: int,
) -> str:
    """Assign one cell. Earlier cells win when a review matches more than one rule."""
    tfidf_wrong = tfidf_pred != label
    gru128_wrong = gru128_pred != label
    gru256_wrong = gru256_pred != label
    gru512_wrong = gru512_pred != label
    if length_group == "long" and token_count > PREFIX_TOKENS and gru256_wrong and not gru512_wrong:
        return "truncation_recovered"
    if length_group == "long" and token_count > LONG_TOKEN_LIMIT and gru512_wrong:
        return "still_truncated_and_wrong"
    if (
        length_group == "long"
        and token_count <= PREFIX_TOKENS
        and gru256_wrong
        and not tfidf_wrong
    ):
        return "wrong_without_truncation"
    if length_group == "long" and gru512_wrong and tfidf_wrong:
        return "both_wrong"
    if length_group == "long" and tfidf_wrong and not gru512_wrong:
        return "tfidf_only"
    if length_group == "short" and not gru128_wrong and gru512_wrong:
        return "short_hurt_by_context"
    return "other"


def build_analysis_frame(
    reviews: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    token_lists: list[list[str]],
) -> pd.DataFrame:
    """Join test text to matched predictions and assign an error cell to every review."""
    if list(predictions) != list(MODEL_NAMES):
        raise ValueError("Predictions must provide the six E3 models in a fixed order")
    if len(token_lists) != len(reviews):
        raise ValueError("Token lists and test reviews have different lengths")
    base = reviews.reset_index(drop=True)
    required = {"review_id", "label", "length_group", "word_count", "text_clean"}
    missing = required - set(base.columns)
    if missing:
        raise ValueError(f"Test table is missing {sorted(missing)}")
    for name in MODEL_NAMES:
        check_matched_predictions(base, predictions[name].reset_index(drop=True))

    frame = base.loc[:, ["review_id", "label", "length_group", "word_count", "text_clean"]].copy()
    frame["token_count"] = [len(tokens) for tokens in token_lists]
    prefixes, suffixes = zip(*(prefix_and_suffix(tokens) for tokens in token_lists))
    frame["prefix_256"] = prefixes
    frame["dropped_suffix"] = suffixes
    frame["truncated_at_256"] = (frame["token_count"] > PREFIX_TOKENS).astype(int)
    frame["truncated_at_512"] = (frame["token_count"] > LONG_TOKEN_LIMIT).astype(int)
    for name in MODEL_NAMES:
        prediction = predictions[name].reset_index(drop=True)
        frame[f"{name}_prob"] = prediction["prob"].to_numpy()
        frame[f"{name}_pred"] = prediction["pred"].astype(int).to_numpy()
    frame["cell"] = [
        assign_cell(
            group,
            int(tokens),
            int(label),
            int(tfidf_pred),
            int(gru128_pred),
            int(gru256_pred),
            int(gru512_pred),
        )
        for group, tokens, label, tfidf_pred, gru128_pred, gru256_pred, gru512_pred in zip(
            frame["length_group"],
            frame["token_count"],
            frame["label"],
            frame["tfidf_pred"],
            frame["gru_128_pred"],
            frame["gru_256_pred"],
            frame["gru_512_pred"],
            strict=True,
        )
    ]
    return frame.loc[:, ["review_id", "cell", *SAMPLE_COLUMNS[2:]]]


def select_sample(
    frame: pd.DataFrame, sample_sizes: dict[str, int], seed: int
) -> pd.DataFrame:
    """Draw a fixed-seed sample from each annotation cell, in cell priority order."""
    unknown = set(sample_sizes) - set(CELL_ORDER)
    if unknown or set(CELL_ORDER) - set(sample_sizes):
        raise ValueError("Sample sizes must name the six annotation cells")
    rng = np.random.default_rng(seed)
    parts = []
    for cell in CELL_ORDER:
        requested = int(sample_sizes[cell])
        if requested < 0:
            raise ValueError(f"Negative sample size for {cell}")
        pool = frame.index[frame["cell"] == cell].to_numpy()
        take = min(requested, len(pool))
        if take == 0:
            continue
        chosen = np.sort(rng.choice(pool, size=take, replace=False))
        parts.append(frame.loc[chosen])
    if not parts:
        return frame.iloc[0:0].loc[:, SAMPLE_COLUMNS].copy()
    return pd.concat(parts, ignore_index=True).loc[:, SAMPLE_COLUMNS]


def error_count_frame(
    frame: pd.DataFrame, sample: pd.DataFrame, sample_sizes: dict[str, int]
) -> pd.DataFrame:
    """Count the full test population and the number of reviews actually sampled."""
    rows = []
    for cell in (*CELL_ORDER, "other"):
        rows.append(
            {
                "cell": cell,
                "n": int((frame["cell"] == cell).sum()),
                "sample_n": int((sample["cell"] == cell).sum()) if len(sample) else 0,
                "requested_n": int(sample_sizes.get(cell, 0)),
                "rule": CELL_RULES[cell],
            }
        )
    return pd.DataFrame(rows)


def annotation_sheet(sample: pd.DataFrame) -> pd.DataFrame:
    """Copy the sample and leave human fields blank so they stay distinct from labels."""
    sheet = sample.loc[:, SAMPLE_COLUMNS].copy()
    for column in ANNOTATION_COLUMNS:
        sheet[column] = ""
    return sheet


def annotations_started(sheet: pd.DataFrame) -> bool:
    """True when a person has typed anything into an annotation column."""
    for column in ANNOTATION_COLUMNS:
        if column not in sheet.columns:
            continue
        values = sheet[column].fillna("").astype(str).str.strip()
        if values.ne("").any():
            return True
    return False
