# tests for E3
import pandas as pd

from src.errors import (ANNOTATION_COLUMNS, MODEL_NAMES, annotation_sheet, annotations_started, assign_cell,
                        build_analysis_frame, error_count_frame, prefix_and_suffix, select_sample)


def cell(group, tokens, label, tfidf, gru128, gru256, gru512):
    row = {"length_group": group, "token_count": tokens, "label": label, "tfidf_pred": tfidf,
           "gru_128_pred": gru128, "gru_256_pred": gru256, "gru_512_pred": gru512}
    return assign_cell(row)


def test_earlier_cell_wins():
    # long, cut at 256, gru-512 fixes it (tf-idf also wrong, but the first cell wins)
    assert cell("long", 600, 1, 0, 1, 0, 1) == "truncation_recovered"
    # still cut at 512 and wrong beats both_wrong
    assert cell("long", 600, 1, 0, 0, 0, 0) == "still_truncated_and_wrong"
    # nothing was cut, so this is not a truncation error
    assert cell("long", 100, 1, 1, 0, 0, 0) == "wrong_without_truncation"
    assert cell("long", 400, 0, 1, 1, 1, 1) == "both_wrong"
    assert cell("long", 100, 0, 1, 0, 0, 0) == "tfidf_only"
    assert cell("short", 50, 1, 1, 1, 1, 0) == "short_hurt_by_context"
    assert cell("medium", 600, 1, 0, 1, 0, 0) == "other"


def test_prefix_and_suffix():
    prefix, suffix = prefix_and_suffix([f"w{i}" for i in range(5)], limit=3)
    assert prefix == "w0 w1 w2" and suffix == "w3 w4"
    prefix, suffix = prefix_and_suffix(["only"], limit=256)
    assert prefix == "only" and suffix == ""


def test_sample_and_blank_annotations():
    reviews = pd.DataFrame({
        "review_id": [f"test:{i}" for i in range(6)],
        "label": [1, 1, 1, 0, 0, 1],
        "length_group": ["long", "long", "long", "long", "short", "medium"],
        "word_count": [300, 700, 80, 400, 40, 150],
        "text_clean": ["good movie"] * 6,
    })
    token_lists = [["good"] * n for n in [300, 700, 80, 400, 40, 150]]
    # start with every model right, then make some of them wrong
    predictions = {name: reviews[["review_id", "label", "length_group"]].assign(prob=0.5, pred=reviews["label"])
                   for name in MODEL_NAMES}
    predictions["gru_256"].loc[0, "pred"] = 0  # test:0 recovered at 512
    predictions["gru_512"].loc[1, "pred"] = 0  # test:1 still cut and wrong
    predictions["gru_256"].loc[2, "pred"] = 0  # test:2 wrong without truncation
    predictions["tfidf"].loc[3, "pred"] = 1  # test:3 both wrong
    predictions["gru_512"].loc[3, "pred"] = 1
    predictions["gru_512"].loc[4, "pred"] = 1  # test:4 short hurt by context, test:5 other

    frame = build_analysis_frame(reviews, predictions, token_lists)
    assert frame["cell"].tolist() == ["truncation_recovered", "still_truncated_and_wrong",
                                      "wrong_without_truncation", "both_wrong", "short_hurt_by_context", "other"]
    assert frame.loc[0, "dropped_suffix"] != "" and frame.loc[2, "dropped_suffix"] == ""

    sizes = {c: 1 for c in frame["cell"].unique() if c != "other"}
    sizes["tfidf_only"] = 2  # this cell is empty here
    sample = select_sample(frame, sizes, seed=42)
    assert sample["review_id"].tolist() == select_sample(frame, sizes, seed=42)["review_id"].tolist()
    assert "test:5" not in set(sample["review_id"])  # "other" is never sampled
    assert len(sample) == 5 and sample["review_id"].is_unique

    counts = error_count_frame(frame, sample, sizes)
    assert counts["n"].sum() == len(frame)
    tfidf_row = counts[counts["cell"] == "tfidf_only"].iloc[0]
    assert tfidf_row["sample_n"] == 0 and tfidf_row["requested_n"] == 2

    sheet = annotation_sheet(sample)
    assert list(sheet.columns[-4:]) == ANNOTATION_COLUMNS
    assert not annotations_started(sheet)
    sheet.loc[0, "notes"] = "opinion is in the suffix"
    assert annotations_started(sheet)
