import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import yaml

from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import macro_f1, scores_by_group
from src.rnn import RNNClassifier, ReviewDataset, build_vocab, collate, encode, tokenize
from src.truncation import check_matched_predictions, truncation_rows

splits = ["train", "validation", "test"]
config = None
device = None
OUT = None
frames = None
tokens = None
vocab = None
source_hash = None
vocab_hash = None


def set_seed():
    seed = config["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_time():
    # CUDA work is queued, so wait for it before reading the clock.
    if device.type == "cuda":
        torch.cuda.synchronize()

    return time.perf_counter()


def make_loader(split, limit):
    encoded = [encode(review, vocab, limit) for review in tokens[split]]
    labels = frames[split]["label"].tolist()
    dataset = ReviewDataset(encoded, labels)

    # Validation and test stay in table order so predictions line up with review IDs.
    is_train = split == "train"
    batch_size = 128
    generator = None
    if is_train:
        batch_size = config["batch_size"]
        generator = torch.Generator().manual_seed(config["seed"])

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        collate_fn=collate,
        generator=generator,
    )


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probabilities = []

    for x, lengths, _ in loader:
        logits = model(x.to(device), lengths)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(probabilities)


def train_model(model_type, limit):
    # Start each model and limit from the same seed, even when running just one pair.
    set_seed()
    condition = f"{model_type}_{limit}"
    loaders = {split: make_loader(split, limit) for split in splits}

    model = RNNClassifier(
        len(vocab),
        model_type,
        config["embedding_dim"],
        config["hidden_size"],
        bidirectional=config["bidirectional"],
        dropout=config["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss()

    best_f1 = -1
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []

    training_started = get_time()

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total_loss = 0

        for x, lengths, labels in loaders["train"]:
            optimizer.zero_grad()
            logits = model(x.to(device), lengths)
            loss = loss_fn(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            total_loss += loss.item() * len(labels)

        # Choose the checkpoint using validation Macro F1 and a fixed 0.5 threshold.
        probs = predict(model, loaders["validation"])
        preds = (probs >= 0.5).astype(int)

        val_f1 = macro_f1(frames["validation"]["label"], preds)

        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(frames["train"]),
                "validation_macro_f1": val_f1,
                "elapsed_seconds": get_time() - training_started,
            }
        )

        print(f"{condition} | Epoch {epoch} | Val F1: {val_f1:.4f}", flush=True)

        # Ties keep the earlier checkpoint and count toward patience.
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            # Clone the weights so later training steps cannot change this checkpoint.
            best_state = {
                name: weight.detach().cpu().clone()
                for name, weight in model.state_dict().items()
            }
            bad_epochs = 0

        else:
            bad_epochs += 1

            if bad_epochs >= config["patience"]:
                break

    train_seconds = get_time() - training_started

    # Restore the chosen epoch before saving predictions for either split.
    model.load_state_dict(best_state)

    folder = OUT / condition
    folder.mkdir(exist_ok=True)

    torch.save(best_state, folder / "best_model.pt")
    pd.DataFrame(history).to_csv(folder / "training_log.csv", index=False)

    inference_seconds = {}
    predictions = {}

    for split in ("validation", "test"):
        start = get_time()
        probs = predict(model, loaders[split])
        inference_seconds[split] = get_time() - start

        result = frames[split][["review_id", "label", "length_group"]].copy()

        result["prob"] = probs
        result["pred"] = (probs >= 0.5).astype(int)

        check_matched_predictions(frames[split], result)

        result.to_csv(folder / f"predictions_{split}.csv", index=False)

        predictions[split] = result

    info = {
        "model": model_type,
        "max_tokens": limit,
        "best_epoch": best_epoch,
        "validation_macro_f1": best_f1,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "vocab_size": len(vocab),
        "vocab_sha256": vocab_hash,
        "source_archive_sha256": source_hash,
        "seed": config["seed"],
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "config": config,
    }

    (folder / "info.json").write_text(json.dumps(info, indent=2))

    return predictions["test"], info


def completed_run(model_type, limit):
    # All five files must exist before matching the saved settings to this run.
    folder = OUT / f"{model_type}_{limit}"
    required = (
        "info.json",
        "best_model.pt",
        "training_log.csv",
        "predictions_validation.csv",
        "predictions_test.csv",
    )
    for name in required:
        if not (folder / name).exists():
            return False
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    return (
        info.get("config") == config
        and info.get("device") == str(device)
        and info.get("vocab_sha256") == vocab_hash
        and info.get("source_archive_sha256") == source_hash
    )


def write_report(fractions):
    score_rows = []
    for model_type in config["models"]:
        for limit in config["max_tokens"]:
            folder = OUT / f"{model_type}_{limit}"
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(folder / "predictions_test.csv")
            validation = pd.read_csv(folder / "predictions_validation.csv")
            # Every condition must match the same E0 validation and test rows.
            check_matched_predictions(frames["test"], predictions)
            check_matched_predictions(frames["validation"], validation)
            for score in scores_by_group(predictions):
                score_rows.append(
                    {
                        "model": model_type,
                        "max_tokens": limit,
                        **score,
                        "best_epoch": info["best_epoch"],
                        "train_seconds": info["train_seconds"],
                        "test_inference_seconds": info["inference_seconds"]["test"],
                    }
                )
    results = pd.DataFrame(score_rows)
    test_fractions = fractions.loc[
        fractions["split"] == "test",
        ["max_tokens", "length_group", "truncated_fraction"],
    ]
    results = results.merge(
        test_fractions,
        on=["max_tokens", "length_group"],
        how="left",
        validate="many_to_one",
    )
    if results["truncated_fraction"].isna().any():
        raise ValueError("Missing test truncation fractions")
    results = results.rename(columns={"truncated_fraction": "test_truncated_fraction"})
    results.to_csv(OUT / "test_scores.csv", index=False)

    groups = ["short", "medium", "long"]
    fig, axes = plt.subplots(
        1, len(config["models"]), figsize=(11, 4.5), sharey=True, squeeze=False
    )
    for ax, model_type in zip(axes[0], config["models"]):
        model_scores = results.loc[results["model"] == model_type]
        for limit in config["max_tokens"]:
            subset = model_scores.loc[model_scores["max_tokens"] == limit]
            subset = subset.set_index("length_group")
            ax.plot(groups, subset.loc[groups, "macro_f1"], marker="o", label=f"{limit} tokens")
        ax.set_title(model_type.upper())
        ax.set_xlabel("Review Length Group")
        ax.legend()
    axes[0, 0].set_ylabel("Test Macro F1")
    fig.suptitle("E2: Input Limit and Review Length")
    fig.tight_layout()
    fig.savefig(OUT / "macro_f1_by_length_and_limit.png", dpi=160)
    plt.close(fig)
    summary_columns = [
        "model", "max_tokens", "macro_f1", "test_truncated_fraction", "train_seconds"
    ]
    summary = results.loc[results["length_group"] == "all", summary_columns]
    print(summary.to_string(index=False))


def main():
    global config, device, OUT, frames, tokens, vocab, source_hash, vocab_hash
    parser = argparse.ArgumentParser(description="Run matched E2 truncation experiments")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "truncation.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--only", help="Run one condition, for example lstm_128")
    parser.add_argument(
        "--retrain", action="store_true", help="Train again even when matching outputs exist"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["optimizer"] != "Adam" or config["truncation_side"] != "head":
        parser.error("This script requires the E1 Adam optimizer and head truncation")
    conditions = [
        (model, limit)
        for model in config["models"]
        for limit in config["max_tokens"]
    ]
    condition_names = {f"{model}_{limit}" for model, limit in conditions}
    if args.only and args.only not in condition_names:
        parser.error("--only must name a configured model and token limit")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(device_name)
    OUT = ROOT / "results" / "e2"
    OUT.mkdir(parents=True, exist_ok=True)

    processed_dir = ROOT / "data" / "processed"
    frames = {}
    for split in splits:
        frames[split] = pd.read_parquet(processed_dir / f"{split}.parquet")
    split_sizes = [len(frames[split]) for split in splits]
    if split_sizes != [20000, 5000, 25000]:
        raise ValueError("Unexpected E0 split sizes")
    review_ids = pd.concat(frame["review_id"] for frame in frames.values())
    if review_ids.nunique() != 50000:
        raise ValueError("Review IDs overlap between splits")

    tokens = {}
    for split, frame in frames.items():
        tokens[split] = [tokenize(text) for text in frame["text_clean"]]

    # Every condition uses the same vocabulary, built from full training reviews.
    vocab = build_vocab(
        tokens["train"],
        min_freq=config["min_token_frequency"],
        max_size=config["vocab_size"],
    )
    vocab_path = OUT / "vocab.json"
    vocab_path.write_text(
        json.dumps(vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT / "config_snapshot.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    vocab_hash = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
    audit_path = ROOT / "results" / "e0" / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    source_hash = audit["archive_sha256"]

    fraction_rows = []
    for limit in config["max_tokens"]:
        for split in splits:
            groups = frames[split]["length_group"].tolist()
            rows = truncation_rows(split, tokens[split], groups, limit)
            fraction_rows.extend(rows)
    fractions = pd.DataFrame(fraction_rows)
    fractions.to_csv(OUT / "truncation_fractions.csv", index=False)

    complete = {}
    for model_type, limit in conditions:
        key = f"{model_type}_{limit}"
        ready = completed_run(model_type, limit) and not args.retrain
        if ready:
            print(f"Skipping completed {key}", flush=True)
        elif args.only is None or args.only == key:
            print(f"Training {key} on {device}", flush=True)
            train_model(model_type, limit)
            ready = completed_run(model_type, limit)
            if not ready:
                raise RuntimeError(f"Incomplete output for {key}")
        complete[key] = ready
    # Wait for the full grid so a partial run cannot overwrite the combined report.
    if all(complete.values()):
        write_report(fractions)
    else:
        print("Some conditions remain; the combined E2 report is pending.", flush=True)


if __name__ == "__main__":
    main()
