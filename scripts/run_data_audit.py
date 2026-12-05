# E0: load the data, split it, check it
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # just save the figure, don't open a window
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import (class_counts, duplicate_audit, length_cutoffs, length_group, load_stanford_archive,
                      make_frame, split_summary, stratified_indices)

# settings
# huggingface kept giving HTTP 429, so we use the original archive
ARCHIVE_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
OFFICIAL_TRAIN_SIZE = 25000  # 12,500 pos + 12,500 neg
OFFICIAL_TEST_SIZE = 25000
VALIDATION_SIZE = 5000  # from official train, test is untouched
SPLIT_SEED = 42
QUANTILES = [0.333, 0.667]  # short / medium / long = thirds of the training lengths
RNN_MAX_TOKENS = 256  # only saved in the settings file below, E1 uses it

raw_dir = ROOT / "data" / "raw" / "stanford_archive"
processed_dir = ROOT / "data" / "processed"
out_dir = ROOT / "results" / "e0"
processed_dir.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)


def write_json(path, value):
    # indent=2 so the json files are easy to read
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# 1) read the reviews (downloads the archive the first time)
records, hashes, archive_hash = load_stanford_archive(raw_dir, ARCHIVE_URL, OFFICIAL_TRAIN_SIZE, OFFICIAL_TEST_SIZE)
raw_train = records["train"]
raw_test = records["test"]

# 2) split train into train / val
train_labels = [row["label"] for row in raw_train]
train_indices, validation_indices = stratified_indices(train_labels, VALIDATION_SIZE, SPLIT_SEED)
test_indices = list(range(len(raw_test)))  # keep every official test review
# validation also comes from raw_train, just with different indices
frames = {
    "train": make_frame(raw_train, "train", train_indices, "train"),
    "validation": make_frame(raw_train, "train", validation_indices, "validation"),
    "test": make_frame(raw_test, "test", test_indices, "test"),
}
# no review should be in two splits
all_ids = [i for frame in frames.values() for i in frame["review_id"]]
assert len(set(all_ids)) == len(all_ids), "the same review is in two splits"

# 3) length cutoffs from train only
cutoffs = length_cutoffs(frames["train"]["word_count"].tolist(), QUANTILES)
print("length cutoffs (words):", cutoffs)
# same cutoffs for val and test, so short / medium / long mean the same everywhere
for frame in frames.values():
    frame["length_group"] = frame["word_count"].map(lambda n: length_group(n, cutoffs))

# 4) save the split indices and the tables
# so anyone can rebuild the exact same split
split_info = {
    "split_seed": SPLIT_SEED,
    "official_train_sha256": hashes["train"],
    "official_test_sha256": hashes["test"],
    "train_indices": train_indices,
    "validation_indices": validation_indices,
    "test_indices": test_indices,
}
write_json(ROOT / "data" / "split_indices.json", split_info)
# these 3 tables are what E1-E3 read
for split, frame in frames.items():
    frame.to_parquet(processed_dir / f"{split}.parquet", index=False)

# 5) summary + duplicate check (nothing is removed)
split_summary(frames, cutoffs).to_csv(out_dir / "split_summary.csv", index=False)
duplicates = duplicate_audit(frames)
# everything we found about the data, in one file
audit = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "source": ARCHIVE_URL,
    "download_endpoint": ARCHIVE_URL,
    "archive_sha256": archive_hash,
    "dataset_source": "stanford_archive",
    "raw_sha256": hashes,
    "official_counts": {"train": len(raw_train), "test": len(raw_test)},
    "split_counts": {split: len(frame) for split, frame in frames.items()},
    "class_counts": {split: class_counts(frame) for split, frame in frames.items()},
    "length_quantiles_from_train_only": {"requested": QUANTILES, "lower_words": cutoffs[0], "upper_words": cutoffs[1]},
    "duplicates": duplicates,
}
write_json(out_dir / "audit.json", audit)

# save the settings too
settings = {
    "dataset": {
        "source": "stanford_archive",
        "archive_url": ARCHIVE_URL,
        "official_train_size": OFFICIAL_TRAIN_SIZE,
        "official_test_size": OFFICIAL_TEST_SIZE,
        "validation_size": VALIDATION_SIZE,
        "split_seed": SPLIT_SEED,
    },
    "length_groups": {
        "source": "cleaned_untruncated_review",
        "unit": "whitespace_separated_words",
        "fit_split": "train",
        "quantiles": QUANTILES,
    },
    "primary_experiment": {
        "models": ["logistic_regression", "lstm", "gru"],
        "rnn_max_tokens": RNN_MAX_TOKENS,
        "selection_metric": "validation_macro_f1",
    },
}
write_json(out_dir / "config_snapshot.json", settings)

# 6) smoke test on 50 neg + 50 pos reviews
smoke = frames["train"].groupby("label", group_keys=False).head(50)  # head(50) per label = first 50 neg + first 50 pos
assert len(smoke) == 100
assert set(smoke["length_group"]) <= {"short", "medium", "long"}
write_json(out_dir / "smoke_test.json", {
    "review_count": len(smoke),
    "class_counts": class_counts(smoke),
    "length_group_counts": smoke["length_group"].value_counts().to_dict(),
    "all_clean_text_nonempty": bool(smoke["text_clean"].ne("").all()),
    "note": "Balanced sample from processed training data only; no model was trained.",
})

# 7) length histogram
fig, ax = plt.subplots(figsize=(9, 5))
for split, frame in frames.items():
    # density, since val is smaller
    ax.hist(frame["word_count"], bins=60, histtype="step", density=True, label=split)
# dashed lines = the two cutoffs
ax.axvline(cutoffs[0], color="black", linestyle="--", label="train 33.3% cutoff")
ax.axvline(cutoffs[1], color="gray", linestyle="--", label="train 66.7% cutoff")
ax.set_xlabel("Words in cleaned, untruncated review")
ax.set_ylabel("Density")
ax.set_title("IMDb review lengths by split")
ax.legend()
fig.tight_layout()
fig.savefig(out_dir / "length_histogram.png", dpi=160)
plt.close(fig)

# short summary in the terminal
print("split sizes:", audit["split_counts"])
print("class counts:", audit["class_counts"])
print("cross-split duplicate groups:",
      {name: duplicates[name]["cross_split_groups"] for name in ["exact", "normalized_candidate"]})
print("saved E0 outputs to", out_dir)
