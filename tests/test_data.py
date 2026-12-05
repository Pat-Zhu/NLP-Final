# tests for E0
import io
import tarfile

import pandas as pd

from src.data import (clean_review, duplicate_audit, length_cutoffs, length_group, load_stanford_archive,
                      make_frame, stratified_indices, word_count)


def test_cleaning_keeps_negation_and_punctuation():
    cleaned = clean_review("I do not like it!<br /><BR>  Still,\n not awful.")
    assert cleaned == "I do not like it! Still, not awful."
    assert word_count(cleaned) == 8


def test_split_is_repeatable_and_stratified():
    labels = [0] * 100 + [1] * 100
    train, val = stratified_indices(labels, validation_size=40, seed=42)
    assert (train, val) == stratified_indices(labels, validation_size=40, seed=42)  # same seed, same split
    assert len(train) == 160 and len(val) == 40
    assert set(train).isdisjoint(val)
    assert sum(labels[i] for i in train) == 80 and sum(labels[i] for i in val) == 20  # still 50/50


def test_length_groups_use_train_cutoffs():
    cutoffs = length_cutoffs([1, 2, 3, 4, 5, 6], [0.333, 0.667])
    assert length_group(1, cutoffs) == "short"
    assert length_group(3, cutoffs) == "medium"
    # a very long val/test review just goes to "long", it can't move the cutoffs
    assert length_group(1000000, cutoffs) == "long"


def test_review_ids_keep_official_test_separate():
    raw = [{"source_index": 0, "text": "Not good.<br /> Really.", "label": 0}]
    train = make_frame(raw, "train", [0], "train")
    test = make_frame(raw, "test", [0], "test")
    assert train.loc[0, "review_id"] == "train:0" and test.loc[0, "review_id"] == "test:0"
    assert train.loc[0, "text_raw"] == raw[0]["text"]
    assert train.loc[0, "text_clean"] == "Not good. Really."


def test_duplicates_are_flagged_not_removed():
    frames = {
        "train": pd.DataFrame({"review_id": ["train:0"], "text_clean": ["Not good!"]}),
        "test": pd.DataFrame({"review_id": ["test:0"], "text_clean": ["not good"]}),
    }
    report = duplicate_audit(frames)
    assert report["exact"]["cross_split_groups"] == 0  # not exactly the same text
    assert report["normalized_candidate"]["cross_split_groups"] == 1  # same after lowercase / no punctuation
    assert report["normalized_candidate"]["cross_split_pair_groups"] == {"train|test": 1}
    assert len(frames["train"]) == len(frames["test"]) == 1


def test_archive_reader_skips_unlabeled(tmp_path):
    # tiny fake archive with one unlabeled review that should be ignored
    files = {
        "aclImdb/train/neg/2_1.txt": "bad",
        "aclImdb/train/pos/1_9.txt": "good",
        "aclImdb/test/neg/3_1.txt": "poor",
        "aclImdb/test/pos/4_9.txt": "great",
        "aclImdb/train/unsup/5_0.txt": "unlabeled",
    }
    with tarfile.open(tmp_path / "aclImdb_v1.tar.gz", "w:gz") as tar:
        for name, text in files.items():
            content = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    records, hashes, archive_hash = load_stanford_archive(tmp_path, "unused", 2, 2)
    assert [row["label"] for row in records["train"]] == [0, 1]  # sorted by file name: neg/ before pos/
    assert [row["source_index"] for row in records["test"]] == [0, 1]
    assert all("unsup" not in row["source_file"] for rows in records.values() for row in rows)
    assert len(hashes["train"]) == len(hashes["test"]) == len(archive_hash) == 64
