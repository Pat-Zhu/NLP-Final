"""Download and audit the labeled IMDb reviews without fitting on held-out data."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
LABELED_MEMBER_RE = re.compile(r"^aclImdb/(train|test)/(pos|neg)/[^/]+\.txt$")


def clean_review(text: str) -> str:
    """Replace HTML line breaks and collapse whitespace without removing negations."""
    return SPACE_RE.sub(" ", BR_RE.sub(" ", text)).strip()


def word_count(cleaned_text: str) -> int:
    return len(cleaned_text.split())


def stratified_indices(
    labels: list[int], validation_size: int, seed: int
) -> tuple[list[int], list[int]]:
    """Split only official train row indices, preserving its class proportions."""
    indices = np.arange(len(labels))
    train, validation = train_test_split(
        indices,
        test_size=validation_size,
        stratify=np.asarray(labels),
        random_state=seed,
    )
    train_ids = sorted(int(i) for i in train)
    validation_ids = sorted(int(i) for i in validation)
    assert not set(train_ids).intersection(validation_ids)
    assert len(train_ids) + len(validation_ids) == len(labels)
    return train_ids, validation_ids


def length_cutoffs(
    train_lengths: list[int], quantiles: list[float]
) -> tuple[float, float]:
    """Fit cutoffs using training lengths only."""
    if (
        len(train_lengths) == 0
        or len(quantiles) != 2
        or not 0 < quantiles[0] < quantiles[1] < 1
    ):
        raise ValueError(
            "Expected nonempty training lengths and two increasing quantiles"
        )
    lower, upper = np.quantile(train_lengths, quantiles, method="linear")
    return float(lower), float(upper)


def length_group(length: int, cutoffs: tuple[float, float]) -> str:
    if length <= cutoffs[0]:
        return "short"
    if length <= cutoffs[1]:
        return "medium"
    return "long"


def load_stanford_archive(
    raw_dir: Path, url: str, expected_train: int, expected_test: int
) -> tuple[dict[str, list[dict]], dict[str, str], str]:
    """Read labeled files from the original Stanford archive in sorted path order."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "aclImdb_v1.tar.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".tar.gz.part")
        try:
            with requests.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)

    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    source_rows: dict[str, list[tuple[str, str, int]]] = {"train": [], "test": []}
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            match = LABELED_MEMBER_RE.fullmatch(member.name)
            if not (member.isfile() and match):
                continue
            file = tar.extractfile(member)
            if file is None:
                raise ValueError(f"Could not read archive member {member.name}")
            text = file.read().decode("utf-8")
            label = 1 if match.group(2) == "pos" else 0
            source_rows[match.group(1)].append((member.name, text, label))

    records_by_split = {}
    hashes = {}
    for split, expected in (("train", expected_train), ("test", expected_test)):
        rows = sorted(source_rows[split], key=lambda item: item[0])
        if len(rows) != expected or Counter(label for _, _, label in rows) != {
            0: expected // 2,
            1: expected // 2,
        }:
            raise ValueError(f"Unexpected labeled counts in Stanford {split} archive")
        records = [
            {"source_index": index, "source_file": name, "text": text, "label": label}
            for index, (name, text, label) in enumerate(rows)
        ]
        raw_path = raw_dir / f"{split}.jsonl"
        raw_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            encoding="utf-8",
        )
        hashes[split] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        records_by_split[split] = records
    return records_by_split, hashes, archive_hash


def make_frame(
    records: list[dict], source_split: str, indices: list[int], split: str
) -> pd.DataFrame:
    selected = [records[i] for i in indices]
    frame = pd.DataFrame(
        {
            "review_id": [f"{source_split}:{i}" for i in indices],
            "source_index": indices,
            "label": [row["label"] for row in selected],
            "text_raw": [row["text"] for row in selected],
        }
    )
    frame["text_clean"] = frame["text_raw"].map(clean_review)
    frame["word_count"] = frame["text_clean"].map(word_count)
    frame["split"] = split
    if frame["text_clean"].eq("").any():
        raise ValueError(f"Empty cleaned review in {split}")
    return frame


def duplicate_audit(frames: dict[str, pd.DataFrame]) -> dict:
    """Flag exact and punctuation/case-normalized candidates; never remove rows."""
    groups = {"exact": defaultdict(list), "normalized_candidate": defaultdict(list)}
    for split, frame in frames.items():
        for review_id, text in zip(
            frame["review_id"], frame["text_clean"], strict=True
        ):
            exact = hashlib.sha256(text.encode("utf-8")).hexdigest()
            normalized = SPACE_RE.sub(" ", PUNCT_RE.sub(" ", text.lower())).strip()
            candidate = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            groups["exact"][exact].append((split, review_id))
            groups["normalized_candidate"][candidate].append((split, review_id))

    report = {}
    for name, fingerprints in groups.items():
        duplicates = [members for members in fingerprints.values() if len(members) > 1]
        cross_split = [
            members
            for members in duplicates
            if len({split for split, _ in members}) > 1
        ]
        pair_counts: Counter[str] = Counter()
        affected_ids: dict[str, set[str]] = defaultdict(set)
        for members in cross_split:
            splits = [
                split
                for split in ("train", "validation", "test")
                if split in {s for s, _ in members}
            ]
            for left, right in combinations(splits, 2):
                pair_counts[f"{left}|{right}"] += 1
            for split, review_id in members:
                affected_ids[split].add(review_id)
        report[name] = {
            "duplicate_groups": len(duplicates),
            "cross_split_groups": len(cross_split),
            "cross_split_pair_groups": dict(sorted(pair_counts.items())),
            "affected_review_ids_by_split": {
                split: sorted(ids) for split, ids in sorted(affected_ids.items())
            },
            "cross_split_examples": [
                [review_id for _, review_id in members[:10]]
                for members in cross_split[:20]
            ],
        }
    report["note"] = (
        "Normalized candidates match after lowercasing and removing punctuation; "
        "this is not a comprehensive fuzzy near-duplicate search. No rows were removed."
    )
    return report


def split_summary(
    frames: dict[str, pd.DataFrame], cutoffs: tuple[float, float]
) -> pd.DataFrame:
    rows = []
    for split, frame in frames.items():
        for group in ("all", "short", "medium", "long"):
            part = (
                frame if group == "all" else frame.loc[frame["length_group"] == group]
            )
            lengths = part["word_count"]
            rows.append(
                {
                    "split": split,
                    "length_group": group,
                    "count": len(part),
                    "positive_count": int(part["label"].sum()),
                    "positive_fraction": (
                        float(part["label"].mean()) if len(part) else None
                    ),
                    "min_words": int(lengths.min()) if len(part) else None,
                    "median_words": float(lengths.median()) if len(part) else None,
                    "max_words": int(lengths.max()) if len(part) else None,
                    "train_lower_cutoff": cutoffs[0],
                    "train_upper_cutoff": cutoffs[1],
                }
            )
    return pd.DataFrame(rows)


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = Counter(int(label) for label in frame["label"])
    return {"negative": counts[0], "positive": counts[1]}
