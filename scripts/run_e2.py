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
    if device.type == "cuda":
        torch.cuda.synchronize()

    return time.perf_counter()


# ==================== DataLoader ====================


def make_loader(split, limit):
    dataset = ReviewDataset(
        [encode(text, vocab, limit) for text in tokens[split]],
        frames[split]["label"].tolist(),
    )

    is_train = split == "train"

    return DataLoader(
        dataset,
        batch_size=config["batch_size"] if is_train else 128,
        shuffle=is_train,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config["seed"]) if is_train else None,
    )


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probabilities = []

    for x, lengths, _ in loader:
        logits = model(x.to(device), lengths)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(probabilities)


# ==================== Model Training ====================


def train_model(model_type, limit):

    set_seed()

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

    start = get_time()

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

        # Validation
        probs = predict(model, loaders["validation"])
        preds = (probs >= 0.5).astype(int)

        val_f1 = macro_f1(frames["validation"]["label"], preds)

        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(frames["train"]),
                "validation_macro_f1": val_f1,
                "elapsed_seconds": get_time() - start,
            }
        )

        print(
            f"{model_type}_{limit} | " f"Epoch {epoch} | Val F1: {val_f1:.4f}",
            flush=True,
        )

        # Early stopping
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            bad_epochs = 0

        else:
            bad_epochs += 1

            if bad_epochs >= config["patience"]:
                break

    train_seconds = get_time() - start

    model.load_state_dict(best_state)

    # Save model and training history
    folder = OUT / f"{model_type}_{limit}"
    folder.mkdir(exist_ok=True)

    torch.save(best_state, folder / "best_model.pt")

    pd.DataFrame(history).to_csv(folder / "training_log.csv", index=False)

    # Generate validation and test predictions
    inference_seconds = {}
    predictions = {}

    for split in ["validation", "test"]:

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
    folder = OUT / f"{model_type}_{limit}"
    required = ("info.json", "best_model.pt", "training_log.csv",
                "predictions_validation.csv", "predictions_test.csv")
    if not all((folder / name).exists() for name in required):
        return False
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    return (info.get("config") == config
            and info.get("device") == str(device)
            and info.get("vocab_sha256") == vocab_hash
            and info.get("source_archive_sha256") == source_hash)


def write_report(fractions):
    results = []
    reference = None
    for model_type in config["models"]:
        for limit in config["max_tokens"]:
            folder = OUT / f"{model_type}_{limit}"
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(folder / "predictions_test.csv")
            validation = pd.read_csv(folder / "predictions_validation.csv")
            check_matched_predictions(frames["test"], predictions)
            check_matched_predictions(frames["validation"], validation)
            if reference is not None:
                check_matched_predictions(reference, predictions)
            reference = predictions
            for score in scores_by_group(predictions):
                results.append({"model": model_type, "max_tokens": limit, **score,
                                "best_epoch": info["best_epoch"],
                                "train_seconds": info["train_seconds"],
                                "test_inference_seconds": info["inference_seconds"]["test"]})
    results = pd.DataFrame(results)
    test_fractions = fractions.loc[
        fractions["split"] == "test",
        ["max_tokens", "length_group", "truncated_fraction"],
    ]
    results = results.merge(test_fractions, on=["max_tokens", "length_group"],
                            how="left", validate="many_to_one")
    if results["truncated_fraction"].isna().any():
        raise ValueError("Missing test truncation fractions")
    results = results.rename(columns={"truncated_fraction": "test_truncated_fraction"})
    results.to_csv(OUT / "test_scores.csv", index=False)

    groups = ["short", "medium", "long"]
    fig, axes = plt.subplots(1, len(config["models"]), figsize=(11, 4.5),
                             sharey=True, squeeze=False)
    for ax, model_type in zip(axes[0], config["models"]):
        for limit in config["max_tokens"]:
            subset = results[(results["model"] == model_type) &
                             (results["max_tokens"] == limit)].set_index("length_group")
            ax.plot(groups, subset.loc[groups, "macro_f1"], marker="o",
                    label=f"{limit} tokens")
        ax.set_title(model_type.upper())
        ax.set_xlabel("Review Length Group")
        ax.legend()
    axes[0, 0].set_ylabel("Test Macro F1")
    fig.suptitle("E2: Input Limit and Review Length")
    fig.tight_layout()
    fig.savefig(OUT / "macro_f1_by_length_and_limit.png", dpi=160)
    plt.close(fig)
    print(results.loc[results["length_group"] == "all",
                      ["model", "max_tokens", "macro_f1", "test_truncated_fraction",
                       "train_seconds"]].to_string(index=False))


def main():
    global config, device, OUT, frames, tokens, vocab, source_hash, vocab_hash
    parser = argparse.ArgumentParser(description="Run matched E2 truncation experiments")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "truncation.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--only", help="Run one condition, for example lstm_128")
    parser.add_argument("--retrain", action="store_true", help="Train again even when matching outputs exist")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["optimizer"] != "Adam" or config["truncation_side"] != "head":
        parser.error("This script requires the E1 Adam optimizer and head truncation")
    conditions = [(model, limit) for model in config["models"]
                  for limit in config["max_tokens"]]
    if args.only and args.only not in {f"{model}_{limit}" for model, limit in conditions}:
        parser.error("--only must name a configured model and token limit")
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(device_name)
    OUT = ROOT / "results" / "e2"
    OUT.mkdir(parents=True, exist_ok=True)

    frames = {split: pd.read_parquet(ROOT / "data" / "processed" / f"{split}.parquet")
              for split in splits}
    if [len(frames[split]) for split in splits] != [20000, 5000, 25000]:
        raise ValueError("Unexpected E0 split sizes")
    if pd.concat(frames.values())["review_id"].nunique() != 50000:
        raise ValueError("Review IDs overlap between splits")
    tokens = {split: [tokenize(text) for text in frames[split]["text_clean"]]
              for split in splits}
    vocab = build_vocab(tokens["train"], min_freq=config["min_token_frequency"],
                        max_size=config["vocab_size"])
    vocab_path = OUT / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    (OUT / "config_snapshot.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    vocab_hash = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
    source_hash = json.loads((ROOT / "results" / "e0" / "audit.json").read_text(
        encoding="utf-8"))["archive_sha256"]

    fractions = pd.DataFrame([
        row for limit in config["max_tokens"] for split in splits
        for row in truncation_rows(split, tokens[split],
                                   frames[split]["length_group"].tolist(), limit)
    ])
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
    if all(complete.values()):
        write_report(fractions)
    else:
        print("Some conditions remain; the combined E2 report is pending.", flush=True)


if __name__ == "__main__":
    main()
