"""Run E0: download, split, and audit the labeled IMDb dataset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    class_counts,
    duplicate_audit,
    length_cutoffs,
    length_group,
    load_stanford_archive,
    make_frame,
    split_summary,
    stratified_indices,
)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_length_histogram(frames, cutoffs, path: Path) -> None:
    lower, upper = cutoffs
    fig, ax = plt.subplots(figsize=(9, 5))
    # Use densities so the smaller validation split can share the same scale.
    for split, frame in frames.items():
        ax.hist(frame["word_count"], bins=60, histtype="step", density=True, label=split)
    ax.axvline(lower, color="black", linestyle="--", label="train 33.3% cutoff")
    ax.axvline(upper, color="gray", linestyle="--", label="train 66.7% cutoff")
    ax.set_xlabel("Words in cleaned, untruncated review")
    ax.set_ylabel("Density")
    ax.set_title("IMDb review lengths by split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    if dataset["source"] != "stanford_archive":
        raise ValueError("E0 currently supports the original Stanford archive only")
    raw_dir = ROOT / "data" / "raw" / "stanford_archive"
    processed_dir = ROOT / "data" / "processed"
    output_dir = ROOT / "results" / "e0"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_url = dataset["archive_url"]
    records, hashes, archive_hash = load_stanford_archive(
        raw_dir,
        source_url,
        dataset["official_train_size"],
        dataset["official_test_size"],
    )
    raw_train = records["train"]
    raw_test = records["test"]

    # Draw validation only from Stanford's training reviews. Stratification
    # preserves the sentiment proportions, and the seed makes the draw repeatable.
    train_labels = [row["label"] for row in raw_train]
    split_seed = dataset["split_seed"]
    train_indices, validation_indices = stratified_indices(
        train_labels, dataset["validation_size"], split_seed
    )
    test_indices = list(range(len(raw_test)))  # Keep every official test review.
    frames = {
        "train": make_frame(raw_train, "train", train_indices, "train"),
        "validation": make_frame(raw_train, "train", validation_indices, "validation"),
        "test": make_frame(raw_test, "test", test_indices, "test"),
    }
    # Both train and validation use the original train IDs, so the same review
    # appearing in both splits would show up as a repeated ID here.
    review_ids = set()
    for frame in frames.values():
        review_ids.update(frame["review_id"])
    if len(review_ids) != sum(len(frame) for frame in frames.values()):
        raise ValueError("Split review IDs overlap")

    # Learn the boundaries from training word counts and apply them unchanged
    # to validation and test. Later models can truncate text without moving
    # a review to a different length group.
    train_lengths = frames["train"]["word_count"].tolist()
    quantiles = config["length_groups"]["quantiles"]
    cutoffs = length_cutoffs(train_lengths, quantiles)
    for frame in frames.values():
        frame["length_group"] = frame["word_count"].map(lambda count: length_group(count, cutoffs))

    # These indices address rows in the ordered source JSONL. The hashes let us
    # check that the indices are being used with the same source rows.
    split_info = {
        "split_seed": split_seed,
        "official_train_sha256": hashes["train"],
        "official_test_sha256": hashes["test"],
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
    }
    write_json(ROOT / "data" / "split_indices.json", split_info)
    for split, frame in frames.items():
        frame.to_parquet(processed_dir / f"{split}.parquet", index=False)

    summary = split_summary(frames, cutoffs)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    # Record repeated text separately. The generated splits keep all reviews.
    duplicates = duplicate_audit(frames)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_url,
        "download_endpoint": source_url,
        "archive_sha256": archive_hash,
        "dataset_source": dataset["source"],
        "raw_sha256": hashes,
        "official_counts": {"train": len(raw_train), "test": len(raw_test)},
        "split_counts": {split: len(frame) for split, frame in frames.items()},
        "class_counts": {split: class_counts(frame) for split, frame in frames.items()},
        "length_quantiles_from_train_only": {
            "requested": quantiles,
            "lower_words": cutoffs[0],
            "upper_words": cutoffs[1],
        },
        "duplicates": duplicates,
    }
    write_json(output_dir / "audit.json", audit)
    write_json(output_dir / "config_snapshot.json", config)

    # Take the first 50 rows of each sentiment class. This gives us a repeatable
    # check that the processed training data has text and valid length groups.
    smoke = frames["train"].groupby("label", group_keys=False).head(50)
    smoke_groups = set(smoke["length_group"])
    if len(smoke) != 100 or not smoke_groups.issubset({"short", "medium", "long"}):
        raise ValueError("The 100-review smoke check failed")
    write_json(
        output_dir / "smoke_test.json",
        {
            "review_count": len(smoke),
            "class_counts": class_counts(smoke),
            "length_group_counts": smoke["length_group"].value_counts().to_dict(),
            "all_clean_text_nonempty": bool(smoke["text_clean"].ne("").all()),
            "note": "Balanced sample from processed training data only; no model was trained.",
        },
    )

    save_length_histogram(frames, cutoffs, output_dir / "length_histogram.png")

    duplicate_warnings = {}
    for name, details in duplicates.items():
        if isinstance(details, dict):
            duplicate_warnings[name] = details["cross_split_groups"]
    console_summary = {
        "split_counts": audit["split_counts"],
        "class_counts": audit["class_counts"],
        "length_cutoffs": audit["length_quantiles_from_train_only"],
        "duplicate_warnings": duplicate_warnings,
    }
    print(json.dumps(console_summary, indent=2))
    print(f"Saved E0 outputs to {output_dir}")


if __name__ == "__main__":
    main()
