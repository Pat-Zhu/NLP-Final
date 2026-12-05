# E3 helper functions
import numpy as np
import pandas as pd

from src.truncation import check_matched_predictions

PREFIX_TOKENS = 256  # what the 256-token models see
LONG_TOKEN_LIMIT = 512  # what the 512-token models see

# first matching cell wins
CELL_ORDER = [
    "truncation_recovered",
    "still_truncated_and_wrong",
    "wrong_without_truncation",
    "both_wrong",
    "tfidf_only",
    "short_hurt_by_context",
]

# each rule in words (goes into error_counts.csv)
CELL_RULES = {
    "truncation_recovered": "long review, more than 256 tokens, GRU-256 wrong, GRU-512 right",
    "still_truncated_and_wrong": "long review, more than 512 tokens, GRU-512 wrong",
    "wrong_without_truncation": "long review, 256 tokens or fewer, GRU-256 wrong, TF-IDF right",
    "both_wrong": "long review, 512 tokens or fewer, GRU-512 wrong and TF-IDF wrong",
    "tfidf_only": ("long review, TF-IDF wrong and GRU-512 right, "
                   "excluding reviews already counted as truncation_recovered"),
    "short_hurt_by_context": "short review, GRU-128 right and GRU-512 wrong",
    "other": "test review that matches none of the six annotation cells",
}

# tf-idf from E1, rnns from E2
MODEL_NAMES = ["tfidf", "lstm_256", "lstm_512", "gru_128", "gru_256", "gru_512"]

# filled in by hand
ANNOTATION_COLUMNS = ["reviewer", "agrees_with_dataset_label", "error_reason", "notes"]

# columns of sample.csv, prob + pred for each model
SAMPLE_COLUMNS = ["review_id", "cell", "length_group", "label", "word_count", "token_count",
                  "truncated_at_256", "truncated_at_512"]
for name in MODEL_NAMES:
    SAMPLE_COLUMNS += [f"{name}_prob", f"{name}_pred"]
SAMPLE_COLUMNS += ["text_clean", "prefix_256", "dropped_suffix"]


def prefix_and_suffix(tokens, limit=PREFIX_TOKENS):
    # the part the model saw, and the part it never saw
    return " ".join(tokens[:limit]), " ".join(tokens[limit:])


def assign_cell(row):
    # same order as CELL_ORDER
    long = row["length_group"] == "long"
    tokens = row["token_count"]
    tfidf_wrong = row["tfidf_pred"] != row["label"]
    gru128_wrong = row["gru_128_pred"] != row["label"]
    gru256_wrong = row["gru_256_pred"] != row["label"]
    gru512_wrong = row["gru_512_pred"] != row["label"]

    # gru-256 wrong but gru-512 right -> the end of the review helped
    if long and tokens > PREFIX_TOKENS and gru256_wrong and not gru512_wrong:
        return "truncation_recovered"
    # still cut at 512 and still wrong
    if long and tokens > LONG_TOKEN_LIMIT and gru512_wrong:
        return "still_truncated_and_wrong"
    # nothing was cut, gru wrong but tf-idf right
    if long and tokens <= PREFIX_TOKENS and gru256_wrong and not tfidf_wrong:
        return "wrong_without_truncation"
    # both model types wrong
    if long and gru512_wrong and tfidf_wrong:
        return "both_wrong"
    # gru right, tf-idf wrong
    if long and tfidf_wrong and not gru512_wrong:
        return "tfidf_only"
    # short review where more context made gru worse
    if row["length_group"] == "short" and not gru128_wrong and gru512_wrong:
        return "short_hurt_by_context"
    return "other"


def build_analysis_frame(reviews, predictions, token_lists):
    # one row per test review with all 6 predictions and its cell
    base = reviews.reset_index(drop=True)
    # all 6 files must be the same reviews in the same order
    for name in MODEL_NAMES:
        check_matched_predictions(base, predictions[name].reset_index(drop=True))

    frame = base[["review_id", "label", "length_group", "word_count", "text_clean"]].copy()
    frame["token_count"] = [len(tokens) for tokens in token_lists]
    # what got cut at 256 tokens
    split_text = [prefix_and_suffix(tokens) for tokens in token_lists]
    frame["prefix_256"] = [prefix for prefix, _ in split_text]
    frame["dropped_suffix"] = [suffix for _, suffix in split_text]
    frame["truncated_at_256"] = (frame["token_count"] > PREFIX_TOKENS).astype(int)
    frame["truncated_at_512"] = (frame["token_count"] > LONG_TOKEN_LIMIT).astype(int)
    # add prob + pred for each model
    for name in MODEL_NAMES:
        pred = predictions[name].reset_index(drop=True)
        frame[f"{name}_prob"] = pred["prob"].to_numpy()
        frame[f"{name}_pred"] = pred["pred"].astype(int).to_numpy()
    # put every review in one cell
    frame["cell"] = [assign_cell(row) for _, row in frame.iterrows()]
    return frame[SAMPLE_COLUMNS]


def select_sample(frame, sample_sizes, seed):
    # random reviews from each cell, same seed -> same sample
    rng = np.random.default_rng(seed)
    parts = []
    for cell in CELL_ORDER:
        pool = frame.index[frame["cell"] == cell].to_numpy()
        take = min(sample_sizes[cell], len(pool))  # a cell can be smaller than what we asked for
        if take == 0:
            continue
        chosen = np.sort(rng.choice(pool, size=take, replace=False))  # sorted so they stay in test order
        parts.append(frame.loc[chosen])
    if not parts:  # nothing sampled (only happens in the tests)
        return frame.iloc[0:0][SAMPLE_COLUMNS].copy()
    return pd.concat(parts, ignore_index=True)[SAMPLE_COLUMNS]


def error_count_frame(frame, sample, sample_sizes):
    # size of each cell in the full test set, and how many we sampled
    rows = []
    for cell in CELL_ORDER + ["other"]:
        rows.append({
            "cell": cell,
            "n": int((frame["cell"] == cell).sum()),
            "sample_n": int((sample["cell"] == cell).sum()),
            "requested_n": int(sample_sizes.get(cell, 0)),
            "rule": CELL_RULES[cell],
        })
    return pd.DataFrame(rows)


def annotation_sheet(sample):
    # sample + empty columns for the reviewer
    sheet = sample[SAMPLE_COLUMNS].copy()
    for column in ANNOTATION_COLUMNS:
        sheet[column] = ""
    return sheet


def annotations_started(sheet):
    # so we don't overwrite someone's notes
    for column in ANNOTATION_COLUMNS:
        if column in sheet.columns:
            values = sheet[column].fillna("").astype(str).str.strip()
            if (values != "").any():
                return True
    return False
