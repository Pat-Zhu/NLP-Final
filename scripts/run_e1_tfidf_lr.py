# E1 baseline: TF-IDF + logistic regression
# run from the repo root: python scripts/run_e1_tfidf_lr.py
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import macro_f1, scores_by_group

# settings
NGRAMS = (1, 2)  # unigrams + bigrams so things like "not good" become a feature
MIN_DF = 2  # drop words that only show up in one review
MAX_FEATURES = 200000
# first try was 0.25-16 and 16 was the best, so I added 32 and 64 to check it wasn't just the edge
C_VALUES = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
SEED = 42

out_dir = ROOT / "results" / "e1" / "tfidf_lr"
out_dir.mkdir(parents=True, exist_ok=True)

# load the splits made in E0
train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
val = pd.read_parquet(ROOT / "data" / "processed" / "validation.parquet")
test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
print(len(train), "train", len(val), "val", len(test), "test")

# tf-idf, fit on train only, val/test only get transform()
start = time.time()
vectorizer = TfidfVectorizer(ngram_range=NGRAMS, min_df=MIN_DF, max_features=MAX_FEATURES, sublinear_tf=True)
X_train = vectorizer.fit_transform(train["text_clean"])
X_val = vectorizer.transform(val["text_clean"])
X_test = vectorizer.transform(test["text_clean"])
print(f"vocab size: {len(vectorizer.vocabulary_)}  ({time.time() - start:.0f}s)")

# pick C using validation macro f1 (test is not touched here)
search = []
best_f1, best_c = -1, None
for c in C_VALUES:
    model = LogisticRegression(C=c, solver="liblinear", max_iter=2000, random_state=SEED)
    model.fit(X_train, train["label"])
    val_f1 = macro_f1(val["label"], model.predict(X_val))
    search.append({"C": c, "val_macro_f1": val_f1})
    print(f"C = {c:<5}  val macro f1 = {val_f1:.4f}")
    if val_f1 > best_f1:  # strict >, so on a tie we keep the smaller C
        best_f1, best_c = val_f1, c
print("picked C =", best_c)
pd.DataFrame(search).to_csv(out_dir / "c_search.csv", index=False)

# refit with the chosen C, so the runtime number is for one model
start = time.time()
best_model = LogisticRegression(C=best_c, solver="liblinear", max_iter=2000, random_state=SEED)
best_model.fit(X_train, train["label"])
train_seconds = time.time() - start

# save predictions for val and test (no review text, just ids)
for name, df, X in [("validation", val, X_val), ("test", test, X_test)]:
    out = df[["review_id", "label", "length_group"]].copy()
    out["prob"] = best_model.predict_proba(X)[:, 1]  # P(positive)
    out["pred"] = (out["prob"] >= 0.5).astype(int)
    out.to_csv(out_dir / f"predictions_{name}.csv", index=False)
    if name == "test":
        test_pred = out

# quick look at test, the full comparison is in run_e1_report.py
rows = scores_by_group(test_pred)
for r in rows:
    print(f"test {r['length_group']:<6} acc={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f}")

info = {"C": best_c, "val_macro_f1": best_f1, "train_seconds": train_seconds,
        "ngrams": list(NGRAMS), "min_df": MIN_DF, "max_features": MAX_FEATURES}
(out_dir / "info.json").write_text(json.dumps(info, indent=2))
