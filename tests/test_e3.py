"""E3 checks for exclusive error cells, sampling, and blank annotation fields."""

import pandas as pd

from src.errors import (
    ANNOTATION_COLUMNS,
    annotation_sheet,
    annotations_started,
    assign_cell,
    build_analysis_frame,
    error_count_frame,
    prefix_and_suffix,
    select_sample,
)


def _row(group, tokens, label, tfidf, gru128, gru256, gru512):
    return assign_cell(group, tokens, label, tfidf, gru128, gru256, gru512)


def test_earlier_cell_wins_when_rules_overlap():
    # Long, still truncated, GRU recovers at 512, and TF-IDF is also wrong.
    assert _row("long", 600, 1, 0, 1, 0, 1) == "truncation_recovered"
    # Still truncated and wrong outranks the both-wrong cell.
    assert _row("long", 600, 1, 0, 0, 0, 0) == "still_truncated_and_wrong"
    # A fully visible long review is not called a truncation error.
    assert _row("long", 100, 1, 1, 0, 0, 0) == "wrong_without_truncation"
    # Both wrong only after the truncation cells have been skipped.
    assert _row("long", 400, 0, 1, 1, 1, 1) == "both_wrong"
    assert _row("long", 100, 0, 1, 0, 0, 0) == "tfidf_only"
    assert _row("short", 50, 1, 1, 1, 1, 0) == "short_hurt_by_context"
    assert _row("medium", 600, 1, 0, 1, 0, 0) == "other"


def test_prefix_keeps_the_head_and_reports_the_dropped_tail():
    tokens = [f"w{i}" for i in range(5)]
    prefix, suffix = prefix_and_suffix(tokens, limit=3)
    assert prefix == "w0 w1 w2"
    assert suffix == "w3 w4"
    prefix, suffix = prefix_and_suffix(["only"], limit=256)
    assert prefix == "only" and suffix == ""


def _predictions(frame):
    names = ("tfidf", "lstm_256", "lstm_512", "gru_128", "gru_256", "gru_512")
    return {
        name: frame[["review_id", "label", "length_group"]].assign(
            prob=0.5, pred=frame["label"]
        )
        for name in names
    }


def test_sample_stays_inside_cells_and_leaves_annotations_blank():
    reviews = pd.DataFrame(
        {
            "review_id": [f"test:{i}" for i in range(6)],
            "label": [1, 1, 1, 0, 0, 1],
            "length_group": ["long", "long", "long", "long", "short", "medium"],
            "word_count": [300, 700, 80, 400, 40, 150],
            "text_clean": ["good movie"] * 6,
        }
    )
    token_lists = [["good"] * n for n in (300, 700, 80, 400, 40, 150)]
    predictions = _predictions(reviews)
    # test:0 recovered, test:1 still truncated, test:2 visible RNN error,
    # test:3 both wrong, test:4 short hurt, test:5 other.
    predictions["gru_256"].loc[0, "pred"] = 0
    predictions["gru_512"].loc[1, "pred"] = 0
    predictions["gru_256"].loc[2, "pred"] = 0
    predictions["tfidf"].loc[3, "pred"] = 1
    predictions["gru_512"].loc[3, "pred"] = 1
    predictions["gru_512"].loc[4, "pred"] = 1

    frame = build_analysis_frame(reviews, predictions, token_lists)
    assert frame["cell"].tolist() == [
        "truncation_recovered",
        "still_truncated_and_wrong",
        "wrong_without_truncation",
        "both_wrong",
        "short_hurt_by_context",
        "other",
    ]
    assert frame.loc[0, "dropped_suffix"] != ""
    assert frame.loc[2, "dropped_suffix"] == ""

    sizes = {cell: 1 for cell in frame["cell"].unique() if cell != "other"}
    sizes["tfidf_only"] = 2
    sample = select_sample(frame, sizes, seed=42)
    again = select_sample(frame, sizes, seed=42)
    assert sample["review_id"].tolist() == again["review_id"].tolist()
    assert "test:5" not in set(sample["review_id"])
    assert sample["review_id"].is_unique
    assert (sample["cell"] != "tfidf_only").all()
    assert len(sample) == 5

    counts = error_count_frame(frame, sample, sizes)
    assert int(counts["n"].sum()) == len(frame)
    assert counts.loc[counts["cell"] == "tfidf_only", "sample_n"].item() == 0
    assert counts.loc[counts["cell"] == "tfidf_only", "requested_n"].item() == 2

    sheet = annotation_sheet(sample)
    assert list(sheet.columns[-4:]) == list(ANNOTATION_COLUMNS)
    assert not annotations_started(sheet)
    sheet.loc[0, "notes"] = "opinion is in the suffix"
    assert annotations_started(sheet)
