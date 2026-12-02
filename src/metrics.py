# metrics for E1, written by hand with numpy instead of using sklearn.metrics
import numpy as np


def confusion(labels, preds):
    # returns tn, fp, fn, tp  (1 = positive review, 0 = negative review)
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    tp = int(np.sum((labels == 1) & (preds == 1)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    fn = int(np.sum((labels == 1) & (preds == 0)))
    return tn, fp, fn, tp


def f1(tp, fp, fn):
    # f1 = 2tp / (2tp + fp + fn), and 0 if there is nothing to score
    if 2 * tp + fp + fn == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)


def accuracy(labels, preds):
    return float(np.mean(np.asarray(labels) == np.asarray(preds)))


def macro_f1(labels, preds):
    tn, fp, fn, tp = confusion(labels, preds)
    f1_pos = f1(tp, fp, fn)
    f1_neg = f1(tn, fn, fp)  # for the negative class, tn plays the role of tp
    return (f1_pos + f1_neg) / 2


def scores_by_group(df):
    # df needs columns label, pred, length_group
    # one row for the whole split and one row per length group
    rows = []
    for group in ["all", "short", "medium", "long"]:
        if group == "all":
            part = df
        else:
            part = df[df["length_group"] == group]
        tn, fp, fn, tp = confusion(part["label"], part["pred"])
        rows.append(
            {
                "length_group": group,
                "n": len(part),
                "accuracy": accuracy(part["label"], part["pred"]),
                "macro_f1": macro_f1(part["label"], part["pred"]),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return rows


def paired_bootstrap(labels, preds_a, preds_b, n_rounds=1000, seed=42):
    # macro f1 of model a minus model b, resampling the SAME reviews for both models
    labels = np.asarray(labels)
    preds_a = np.asarray(preds_a)
    preds_b = np.asarray(preds_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_rounds):
        idx = rng.integers(0, len(labels), size=len(labels))  # sample with replacement
        diffs.append(macro_f1(labels[idx], preds_a[idx]) - macro_f1(labels[idx], preds_b[idx]))
    observed = macro_f1(labels, preds_a) - macro_f1(labels, preds_b)
    # 95% interval from the 2.5% and 97.5% percentiles
    low, high = np.percentile(diffs, [2.5, 97.5])
    return observed, float(low), float(high)
