# E0 helper functions
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)  # <br /> tags in the reviews
SPACE_RE = re.compile(r"\s+")  # any run of spaces / newlines / tabs
PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)  # for the duplicate check
# labeled reviews only, the folder (pos/neg) is the label
LABELED_RE = re.compile(r"^aclImdb/(train|test)/(pos|neg)/[^/]+\.txt$")


def clean_review(text):
    # remove <br /> and extra spaces, keep everything else
    text = BR_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def word_count(cleaned_text):
    # length = number of words in the full review
    return len(cleaned_text.split())


def stratified_indices(labels, validation_size, seed):
    # stratified so both stay 50/50
    indices = np.arange(len(labels))
    train, validation = train_test_split(indices, test_size=validation_size,
                                         stratify=np.asarray(labels), random_state=seed)
    # keep original order
    train_ids = sorted(train.tolist())
    validation_ids = sorted(validation.tolist())
    assert set(train_ids).isdisjoint(validation_ids)
    assert len(train_ids) + len(validation_ids) == len(labels)
    return train_ids, validation_ids


def length_cutoffs(train_lengths, quantiles):
    # only call this on TRAIN lengths
    lower, upper = np.quantile(train_lengths, quantiles, method="linear")
    return float(lower), float(upper)


def length_group(length, cutoffs):
    # on the cutoff -> shorter group
    lower, upper = cutoffs
    if length <= lower:
        return "short"
    if length <= upper:
        return "medium"
    return "long"


def load_stanford_archive(raw_dir, url, expected_train, expected_test):
    # download once, then reuse
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "aclImdb_v1.tar.gz"
    if not archive.exists():
        print("downloading", url)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        archive.write_bytes(response.content)
    # hash of the archive, to check that everyone used the same file
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()

    # read the reviews straight from the tar file, no need to unzip it
    rows = {"train": [], "test": []}
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            match = LABELED_RE.fullmatch(member.name)
            if match is None or not member.isfile():
                continue  # unsup reviews, folders, readme ...
            split, sentiment = match.groups()
            text = tar.extractfile(member).read().decode("utf-8")
            label = 1 if sentiment == "pos" else 0  # pos = 1, neg = 0
            rows[split].append((member.name, text, label))

    records_by_split = {}
    hashes = {}
    for split, expected in [("train", expected_train), ("test", expected_test)]:
        # sort by file name so row i is always the same review
        split_rows = sorted(rows[split], key=lambda r: r[0])
        counts = Counter(label for _, _, label in split_rows)
        # should be 12,500 pos + 12,500 neg
        assert len(split_rows) == expected, f"wrong number of {split} reviews"
        assert counts[0] == counts[1] == expected // 2, f"{split} is not 50/50"
        # source_index = row number after sorting
        records = [{"source_index": i, "source_file": name, "text": text, "label": label}
                   for i, (name, text, label) in enumerate(split_rows)]
        # save as jsonl
        raw_path = raw_dir / f"{split}.jsonl"
        with open(raw_path, "w", encoding="utf-8") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        hashes[split] = hashlib.sha256(raw_path.read_bytes()).hexdigest()  # hash of the jsonl we just wrote
        records_by_split[split] = records
    return records_by_split, hashes, archive_hash


def make_frame(records, source_split, indices, split):
    # val reviews keep their "train:<i>" id
    selected = [records[i] for i in indices]
    frame = pd.DataFrame({
        "review_id": [f"{source_split}:{i}" for i in indices],
        "source_index": indices,
        "label": [row["label"] for row in selected],
        "text_raw": [row["text"] for row in selected],
    })
    # keep the raw text too, the models use text_clean
    frame["text_clean"] = frame["text_raw"].map(clean_review)
    # length of the full review (before truncation)
    frame["word_count"] = frame["text_clean"].map(word_count)
    frame["split"] = split
    # no review should be empty after cleaning
    assert not frame["text_clean"].eq("").any(), f"empty review in {split}"
    return frame


def duplicate_audit(frames):
    # find the same text in different splits (only reported, not deleted)
    exact_groups = defaultdict(list)
    loose_groups = defaultdict(list)
    for split, frame in frames.items():
        for review_id, text in zip(frame["review_id"], frame["text_clean"]):
            exact = hashlib.sha256(text.encode("utf-8")).hexdigest()  # same hash = exact same text
            # looser: "Not good!" == "not good"
            loose = SPACE_RE.sub(" ", PUNCT_RE.sub(" ", text.lower())).strip()
            loose = hashlib.sha256(loose.encode("utf-8")).hexdigest()
            exact_groups[exact].append((split, review_id))
            loose_groups[loose].append((split, review_id))

    # now count the groups that show up in more than one split
    report = {}
    for name, groups in [("exact", exact_groups), ("normalized_candidate", loose_groups)]:
        duplicates = [members for members in groups.values() if len(members) > 1]
        cross_split = []
        pair_counts = Counter()  # "train|test" -> count
        affected_ids = defaultdict(set)
        for members in duplicates:
            member_splits = {split for split, _ in members}
            if len(member_splits) < 2:
                continue  # same split, not a leak
            cross_split.append(members)
            splits = [s for s in ["train", "validation", "test"] if s in member_splits]
            for a, b in combinations(splits, 2):
                pair_counts[f"{a}|{b}"] += 1
            for split, review_id in members:
                affected_ids[split].add(review_id)
        report[name] = {
            "duplicate_groups": len(duplicates),
            "cross_split_groups": len(cross_split),
            "cross_split_pair_groups": dict(sorted(pair_counts.items())),
            "affected_review_ids_by_split": {s: sorted(ids) for s, ids in sorted(affected_ids.items())},
            # first 20 groups, to look at by hand
            "cross_split_examples": [[review_id for _, review_id in members[:10]] for members in cross_split[:20]],
        }
    report["note"] = (
        "Normalized candidates match after lowercasing and removing punctuation; "
        "this is not a comprehensive fuzzy near-duplicate search. No rows were removed."
    )
    return report


def split_summary(frames, cutoffs):
    # count, % positive and min/median/max length per split and group
    rows = []
    for split, frame in frames.items():
        for group in ["all", "short", "medium", "long"]:
            part = frame if group == "all" else frame[frame["length_group"] == group]
            n = len(part)
            rows.append({
                "split": split,
                "length_group": group,
                "count": n,
                "positive_count": int(part["label"].sum()),
                "positive_fraction": float(part["label"].mean()) if n else None,
                "min_words": int(part["word_count"].min()) if n else None,
                "median_words": float(part["word_count"].median()) if n else None,
                "max_words": int(part["word_count"].max()) if n else None,
                "train_lower_cutoff": cutoffs[0],
                "train_upper_cutoff": cutoffs[1],
            })
    return pd.DataFrame(rows)


def class_counts(frame):
    # e.g. {"negative": 10000, "positive": 10000}
    counts = Counter(int(label) for label in frame["label"])
    return {"negative": counts[0], "positive": counts[1]}
