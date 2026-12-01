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

    records, hashes, archive_hash = load_stanford_archive(
        raw_dir, dataset["archive_url"], dataset["official_train_size"], dataset["official_test_size"]
    )
    raw_train, raw_test = records["train"], records["test"]
    train_hash, test_hash = hashes["train"], hashes["test"]
    source_url = dataset["archive_url"]
    train_indices, validation_indices = stratified_indices(
        [row["label"] for row in raw_train], dataset["validation_size"], dataset["split_seed"]
    )
    frames = {
        "train": make_frame(raw_train, "train", train_indices, "train"),
        "validation": make_frame(raw_train, "train", validation_indices, "validation"),
        "test": make_frame(raw_test, "test", list(range(len(raw_test))), "test"),
    }
    if len({review_id for frame in frames.values() for review_id in frame["review_id"]}) != sum(
        len(frame) for frame in frames.values()
    ):
        raise ValueError("Split review IDs overlap")

    cutoffs = length_cutoffs(frames["train"]["word_count"].tolist(), config["length_groups"]["quantiles"])
    for frame in frames.values():
        frame["length_group"] = frame["word_count"].map(lambda count: length_group(count, cutoffs))

    write_json(
        ROOT / "data" / "split_indices.json",
        {
            "split_seed": dataset["split_seed"],
            "official_train_sha256": train_hash,
            "official_test_sha256": test_hash,
            "train_indices": train_indices,
            "validation_indices": validation_indices,
            "test_indices": list(range(len(raw_test))),
        },
    )
    for split, frame in frames.items():
        frame.to_parquet(processed_dir / f"{split}.parquet", index=False)

    summary = split_summary(frames, cutoffs)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    duplicates = duplicate_audit(frames)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_url,
        "download_endpoint": source_url,
        "archive_sha256": archive_hash,
        "dataset_source": dataset["source"],
        "raw_sha256": {"train": train_hash, "test": test_hash},
        "official_counts": {"train": len(raw_train), "test": len(raw_test)},
        "split_counts": {split: len(frame) for split, frame in frames.items()},
        "class_counts": {split: class_counts(frame) for split, frame in frames.items()},
        "length_quantiles_from_train_only": {
            "requested": config["length_groups"]["quantiles"],
            "lower_words": cutoffs[0],
            "upper_words": cutoffs[1],
        },
        "duplicates": duplicates,
    }
    write_json(output_dir / "audit.json", audit)
    write_json(output_dir / "config_snapshot.json", config)

    # A balanced 100-review check of the processed training rows; not a training run.
    smoke = frames["train"].groupby("label", group_keys=False).head(50)
    if len(smoke) != 100 or set(smoke["length_group"]) - {"short", "medium", "long"}:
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

    fig, ax = plt.subplots(figsize=(9, 5))
    for split, frame in frames.items():
        ax.hist(frame["word_count"], bins=60, histtype="step", density=True, label=split)
    ax.axvline(cutoffs[0], color="black", linestyle="--", label="train 33.3% cutoff")
    ax.axvline(cutoffs[1], color="gray", linestyle="--", label="train 66.7% cutoff")
    ax.set(xlabel="Words in cleaned, untruncated review", ylabel="Density", title="IMDb review lengths by split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "length_histogram.png", dpi=160)
    plt.close(fig)

    print(json.dumps({"split_counts": audit["split_counts"], "class_counts": audit["class_counts"],
                      "length_cutoffs": audit["length_quantiles_from_train_only"],
                      "duplicate_warnings": {k: v["cross_split_groups"] for k, v in duplicates.items() if isinstance(v, dict)}}, indent=2))
    print(f"Saved E0 outputs to {output_dir}")


if __name__ == "__main__":
    main()
