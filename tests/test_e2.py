# tests for E2
import pandas as pd
import pytest

from src.rnn import build_vocab, encode, tokenize
from src.truncation import check_matched_predictions, truncation_rows


def test_truncation_fraction():
    token_lists = [tokenize("not good!"), tokenize("very good"), tokenize("bad bad bad bad")]  # 3, 2, 4 tokens
    rows = truncation_rows("test", token_lists, ["short", "medium", "long"], 2)
    by_group = {r["length_group"]: r for r in rows}
    assert by_group["all"]["truncated_n"] == 2
    assert by_group["all"]["truncated_fraction"] == 2 / 3
    assert by_group["short"]["truncated_n"] == 1
    assert by_group["medium"]["truncated_n"] == 0  # exactly at the limit is not cut
    assert by_group["long"]["truncated_n"] == 1


def test_shorter_limit_keeps_the_same_head():
    vocab = build_vocab([tokenize("good good bad"), tokenize("bad movie")], min_freq=1, max_size=10)
    tokens = tokenize("good bad movie!")
    assert encode(tokens, vocab, 2) == encode(tokens, vocab, 4)[:2]


def test_matched_predictions_check():
    reference = pd.DataFrame({"review_id": ["test:0", "test:1"], "label": [0, 1],
                              "length_group": ["short", "long"]})
    check_matched_predictions(reference, reference.copy())  # same file, no error
    changed = reference.copy()
    changed.loc[0, "label"] = 1
    with pytest.raises(ValueError, match="label"):
        check_matched_predictions(reference, changed)
