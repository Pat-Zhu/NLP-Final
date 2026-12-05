# E3: sample wrong predictions to read by hand
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.errors import (LONG_TOKEN_LIMIT, PREFIX_TOKENS, annotation_sheet, annotations_started,
                        build_analysis_frame, error_count_frame, select_sample)
from src.rnn import tokenize

# settings
SEED = 42
TEST_TABLE = "data/processed/test.parquet"
# tf-idf from E1, rnns from E2
PREDICTION_FILES = {
    "tfidf": "results/e1/tfidf_lr/predictions_test.csv",
    "lstm_256": "results/e2/lstm_256/predictions_test.csv",
    "lstm_512": "results/e2/lstm_512/predictions_test.csv",
    "gru_128": "results/e2/gru_128/predictions_test.csv",
    "gru_256": "results/e2/gru_256/predictions_test.csv",
    "gru_512": "results/e2/gru_512/predictions_test.csv",
}
# 48 reviews in total
SAMPLE_SIZES = {
    "truncation_recovered": 12,
    "still_truncated_and_wrong": 8,
    "wrong_without_truncation": 8,
    "both_wrong": 8,
    "tfidf_only": 6,
    "short_hurt_by_context": 6,
}
# allowed values for the reviewer columns
AGREEMENT_VALUES = ["yes", "no", "unsure"]
ERROR_REASONS = ["opinion_in_dropped_suffix", "mixed_or_sarcasm", "plot_without_clear_opinion",
                 "negation_or_contrast", "dataset_label_looks_wrong", "other"]
FORCE = "--force" in sys.argv  # --force overwrites the sheet even if it has notes

out_dir = ROOT / "results" / "e3"
out_dir.mkdir(parents=True, exist_ok=True)
sheet_path = out_dir / "annotation_sheet.csv"

# don't overwrite notes unless --force
if sheet_path.exists() and not FORCE:
    existing = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    if annotations_started(existing):
        sys.exit("annotation_sheet.csv already has notes. Re-run with --force to replace it.")

# test reviews + the 6 prediction files
reviews = pd.read_parquet(ROOT / TEST_TABLE)
predictions = {name: pd.read_csv(ROOT / path) for name, path in PREDICTION_FILES.items()}

# same tokenizer as the rnns
tokens = [tokenize(text) for text in reviews["text_clean"]]
# cell for every review, then the 48-review sample
frame = build_analysis_frame(reviews, predictions, tokens)
sample = select_sample(frame, SAMPLE_SIZES, SEED)
counts = error_count_frame(frame, sample, SAMPLE_SIZES)
sheet = annotation_sheet(sample)

# save the settings too
settings = {
    "seed": SEED,
    "prefix_tokens": PREFIX_TOKENS,
    "long_token_limit": LONG_TOKEN_LIMIT,
    "test_table": TEST_TABLE,
    "predictions": PREDICTION_FILES,
    "sample_sizes": SAMPLE_SIZES,
    "agreement_values": AGREEMENT_VALUES,
    "error_reasons": ERROR_REASONS,
}
(out_dir / "config_snapshot.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
# sample.csv and the sheet have the same rows, the sheet just has the empty columns
counts.to_csv(out_dir / "error_counts.csv", index=False)
sample.to_csv(out_dir / "sample.csv", index=False)
sheet.to_csv(sheet_path, index=False)
print(counts.to_string(index=False))
print(f"wrote {len(sample)} reviews to {out_dir}")
