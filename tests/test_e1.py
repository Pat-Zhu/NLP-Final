# small checks for the E1 code
import numpy as np
import pandas as pd
import torch

from src.metrics import accuracy, confusion, macro_f1, paired_bootstrap, scores_by_group
from src.rnn import UNK, RNNClassifier, ReviewDataset, build_vocab, collate, encode, tokenize


def test_confusion_and_accuracy():
    labels = [0, 0, 1, 1, 1]
    preds = [0, 1, 1, 1, 0]
    assert confusion(labels, preds) == (1, 1, 1, 2)  # tn, fp, fn, tp
    assert accuracy(labels, preds) == 3 / 5


def test_macro_f1_by_hand():
    # positive f1 = 2*2/(4+1+1) = 2/3, negative f1 = 2*1/(2+1+1) = 1/2
    assert np.isclose(macro_f1([0, 0, 1, 1, 1], [0, 1, 1, 1, 0]), (2 / 3 + 1 / 2) / 2)


def test_groups():
    df = pd.DataFrame({"label": [1, 0, 1, 0], "pred": [1, 1, 0, 0],
                       "length_group": ["short", "short", "long", "medium"]})
    rows = {r["length_group"]: r for r in scores_by_group(df)}
    assert rows["all"]["n"] == 4 and rows["short"]["n"] == 2 and rows["long"]["n"] == 1


def test_bootstrap_same_model_is_zero():
    labels = [0, 1] * 50
    preds = [0, 1, 1, 0] * 25
    assert paired_bootstrap(labels, preds, preds, n_rounds=100) == (0, 0, 0)


def test_tokenize_and_vocab():
    assert tokenize("I DON'T like it!") == ["i", "don't", "like", "it", "!"]
    stoi = build_vocab([["good", "good", "bad"], ["good", "bad"]], min_freq=2)
    ids = encode(["good", "bad", "unseen", "good"], stoi, max_tokens=3)
    assert len(ids) == 3 and ids[2] == UNK


def test_padding_does_not_change_output():
    # a short review padded in a batch should get the same score as on its own
    torch.manual_seed(0)
    for rnn_type in ["lstm", "gru"]:
        model = RNNClassifier(20, rnn_type, embed_dim=8, hidden=6, dropout=0.0).eval()
        x, lengths, _ = collate(ReviewDataset([[3, 4, 5], [6, 7, 8, 9, 10]], [1, 0]))
        x1, lengths1, _ = collate(ReviewDataset([[3, 4, 5]], [1]))
        assert torch.allclose(model(x, lengths)[0], model(x1, lengths1)[0], atol=1e-6)
