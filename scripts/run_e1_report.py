# E1 results: put the 3 models together (run after the 3 training scripts)

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import paired_bootstrap, scores_by_group

MODELS = ["tfidf_lr", "lstm", "gru"]
GROUPS = ["all", "short", "medium", "long"]
e1_dir = ROOT / "results" / "e1"

# load test predictions
preds = {m: pd.read_csv(e1_dir / m / "predictions_test.csv") for m in MODELS}
# all 3 files have to be the same reviews in the same order, otherwise the paired bootstrap is wrong
for m in MODELS[1:]:
    assert preds[m]["review_id"].equals(preds["tfidf_lr"]["review_id"])

def score_and_bootstrap(preds, suffix):
    # 1) accuracy / macro f1 / confusion counts per model and length group
    rows = []
    for m in MODELS:
        for r in scores_by_group(preds[m]):
            rows.append({"model": m, **r})
    table = pd.DataFrame(rows)
    table.to_csv(e1_dir / f"test_scores{suffix}.csv", index=False)
    print("test macro f1:")
    print(table.pivot(index="model", columns="length_group", values="macro_f1")[GROUPS].loc[MODELS].round(4))

    # 2) paired bootstrap for the difference between each pair of models
    diff_rows = []
    for a, b in combinations(MODELS, 2):
        for group in GROUPS:
            pa, pb = preds[a], preds[b]
            if group != "all":
                pa = pa[pa["length_group"] == group]
                pb = pb[pb["length_group"] == group]
            diff, low, high = paired_bootstrap(pa["label"], pa["pred"], pb["pred"])
            diff_rows.append({"model_a": a, "model_b": b, "length_group": group,
                              "macro_f1_diff": diff, "ci_low": low, "ci_high": high})
            print(f"{a} - {b} ({group}): {diff:+.4f}  [{low:+.4f}, {high:+.4f}]")
    pd.DataFrame(diff_rows).to_csv(e1_dir / f"bootstrap_differences{suffix}.csv", index=False)
    return table


# main results use the full test set
print("full test set")
table = score_and_bootstrap(preds, "")

# 3) E0 found test reviews that are copies of train/val reviews, so check without them
# (val counts too because it was used to pick C and the epoch)
train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
val = pd.read_parquet(ROOT / "data" / "processed" / "validation.parquet")
test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
seen = set(train["text_clean"]) | set(val["text_clean"])
dup_ids = set(test.loc[test["text_clean"].isin(seen), "review_id"])
print(f"\nwithout the {len(dup_ids)} test reviews that are also in train/val")
dedup_preds = {m: p[~p["review_id"].isin(dup_ids)].reset_index(drop=True) for m, p in preds.items()}
score_and_bootstrap(dedup_preds, "_without_duplicates")

# 4) plot macro f1 by length group
plt.figure(figsize=(7, 4.5))
for m in MODELS:
    part = table[table["model"] == m].set_index("length_group").loc[["short", "medium", "long"]]
    plt.plot(["short", "medium", "long"], part["macro_f1"], marker="o", label=m)
plt.xlabel("review length group")
plt.ylabel("test macro F1")
plt.title("E1: test macro F1 by review length")
plt.legend()
plt.tight_layout()
plt.savefig(e1_dir / "macro_f1_by_length.png", dpi=150)
