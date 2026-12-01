"""Tests for the E0 source, split, length, cleaning, and duplicate safeguards."""

import io
import tarfile

import pandas as pd

from src.data import (
    clean_review,
    duplicate_audit,
    length_cutoffs,
    length_group,
    load_stanford_archive,
    make_frame,
    stratified_indices,
    word_count,
)


def test_cleaning_retains_negation_and_punctuation():
    raw = "I do not like it!<br /><BR>  Still,\n not awful."
    cleaned = clean_review(raw)
    assert cleaned == "I do not like it! Still, not awful."
    assert word_count(cleaned) == 8


def test_stratified_split_is_repeatable_and_disjoint():
    labels = [0] * 100 + [1] * 100
    train, validation = stratified_indices(labels, validation_size=40, seed=42)
    assert (train, validation) == stratified_indices(labels, validation_size=40, seed=42)
    assert len(train) == 160 and len(validation) == 40
    assert set(train).isdisjoint(validation)
    assert sum(labels[i] for i in train) == 80
    assert sum(labels[i] for i in validation) == 20


def test_validation_lengths_cannot_change_train_cutoffs():
    train_lengths = [1, 2, 3, 4, 5, 6]
    cutoffs = length_cutoffs(train_lengths, [0.333, 0.667])
    assert cutoffs == length_cutoffs(train_lengths, [0.333, 0.667])
    assert length_group(1, cutoffs) == "short"
    assert length_group(3, cutoffs) == "medium"
    assert length_group(100000, cutoffs) == "long"
    # Validation/test lengths are deliberately absent from the fitting call.
    validation_lengths = [1000000] * 100
    assert cutoffs == length_cutoffs(train_lengths, [0.333, 0.667])
    assert all(length_group(n, cutoffs) == "long" for n in validation_lengths)


def test_review_ids_keep_official_test_separate():
    raw = [{"source_index": 0, "text": "Not good.<br /> Really.", "label": 0}]
    train = make_frame(raw, "train", [0], "train")
    test = make_frame(raw, "test", [0], "test")
    assert train.loc[0, "review_id"] == "train:0"
    assert test.loc[0, "review_id"] == "test:0"
    assert train.loc[0, "text_raw"] == raw[0]["text"]
    assert train.loc[0, "text_clean"] == "Not good. Really."


def test_cross_split_duplicates_are_flagged_without_removal():
    frames = {
        "train": pd.DataFrame({"review_id": ["train:0"], "text_clean": ["Not good!"]}),
        "test": pd.DataFrame({"review_id": ["test:0"], "text_clean": ["not good"]}),
    }
    report = duplicate_audit(frames)
    assert report["exact"]["cross_split_groups"] == 0
    assert report["normalized_candidate"]["cross_split_groups"] == 1
    assert report["normalized_candidate"]["cross_split_pair_groups"] == {"train|test": 1}
    assert len(frames["train"]) == len(frames["test"]) == 1


def test_archive_reader_keeps_only_labeled_splits(tmp_path):
    archive = tmp_path / "aclImdb_v1.tar.gz"
    entries = {
        "aclImdb/train/neg/2_1.txt": "bad",
        "aclImdb/train/pos/1_9.txt": "good",
        "aclImdb/test/neg/3_1.txt": "poor",
        "aclImdb/test/pos/4_9.txt": "great",
        "aclImdb/train/unsup/5_0.txt": "unlabeled",
    }
    with tarfile.open(archive, "w:gz") as tar:
        for name, text in entries.items():
            content = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    records, hashes, archive_hash = load_stanford_archive(tmp_path, "unused", 2, 2)
    assert [row["label"] for row in records["train"]] == [0, 1]
    assert [row["source_index"] for row in records["test"]] == [0, 1]
    assert all("unsup" not in row["source_file"] for rows in records.values() for row in rows)
    assert len(hashes["train"]) == len(hashes["test"]) == len(archive_hash) == 64
