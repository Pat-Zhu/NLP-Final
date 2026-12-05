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

SPLITS = ("train", "validation", "test")
EVAL_SPLITS = ("validation", "test")
PREDICTION_COLUMNS = ["review_id", "label", "length_group"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_time(device):
    # CUDA queues work asynchronously. Wait here so elapsed times include the
    # GPU work, including the final batch of training or inference.
    if device.type == "cuda":
        torch.cuda.synchronize()

    return time.perf_counter()


def make_loader(frame, vocab, limit, batch_size, seed=None):
    # encode keeps the first 'limit' tokens. The vocabulary and the review's
    # length group are fixed across limits, including for reviews that get cut.
    encoded = [encode(review, vocab, limit) for review in frame["tokens"]]
    labels = frame["label"].tolist()
    dataset = ReviewDataset(encoded, labels)

    # Training gets a seeded shuffle. Validation and test stay in table
    # order so their prediction arrays line up with the original review IDs.
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=seed is not None,
        collate_fn=collate,
        generator=generator,
    )


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probabilities = []

    for x, lengths, _ in loader:
        logits = model(x.to(device), lengths)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(probabilities)


def train_model(model_type, limit, frames, vocab, device, folder, run_settings):
    config = run_settings["config"]
    seed = config["seed"]
    # Reset the seed per condition so running one condition on its own starts
    # from the same random state as it would in the full experiment.
    set_seed(seed)
    train_loader = make_loader(frames["train"], vocab, limit, config["batch_size"], seed)
    eval_loaders = {
        split: make_loader(frames[split], vocab, limit, batch_size=128)
        for split in EVAL_SPLITS
    }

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

    training_started = get_time(device)

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total_loss = 0

        for x, lengths, labels in train_loader:
            optimizer.zero_grad()
            logits = model(x.to(device), lengths)
            loss = loss_fn(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            total_loss += loss.item() * len(labels)

        # Select the checkpoint on validation Macro F1. The 0.5 threshold is
        # fixed, and test predictions are made only after choosing the epoch.
        val_probs = predict(model, eval_loaders["validation"], device)
        val_preds = (val_probs >= 0.5).astype(int)
        val_f1 = macro_f1(frames["validation"]["label"], val_preds)

        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(frames["train"]),
                "validation_macro_f1": val_f1,
                "elapsed_seconds": get_time(device) - training_started,
            }
        )

        print(f"{folder.name} | Epoch {epoch} | Val F1: {val_f1:.4f}", flush=True)

        # Ties keep the earlier checkpoint and count toward patience.
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            # Keep a separate CPU copy. Later optimizer steps still change the
            # live model, even when we train on CPU.
            best_state = {
                name: weight.detach().cpu().clone()
                for name, weight in model.state_dict().items()
            }
            bad_epochs = 0

        else:
            bad_epochs += 1

            if bad_epochs >= config["patience"]:
                break

    train_seconds = get_time(device) - training_started

    # Use the same saved epoch for both validation and test predictions.
    model.load_state_dict(best_state)
    folder.mkdir(exist_ok=True)

    torch.save(best_state, folder / "best_model.pt")
    pd.DataFrame(history).to_csv(folder / "training_log.csv", index=False)

    inference_seconds = {}

    for split, loader in eval_loaders.items():
        start = get_time(device)
        probs = predict(model, loader, device)
        inference_seconds[split] = get_time(device) - start
        result = frames[split][PREDICTION_COLUMNS].copy()
        result["prob"] = probs
        result["pred"] = (probs >= 0.5).astype(int)

        check_matched_predictions(frames[split], result)

        result.to_csv(folder / f"predictions_{split}.csv", index=False)

    # Write the metadata after the checkpoint, log and both prediction files.
    info = {
        "model": model_type,
        "max_tokens": limit,
        "best_epoch": best_epoch,
        "validation_macro_f1": best_f1,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "vocab_size": len(vocab),
        "vocab_sha256": run_settings["vocab_sha256"],
        "source_archive_sha256": run_settings["source_archive_sha256"],
        "seed": seed,
        "device": run_settings["device"],
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "config": config,
    }

    (folder / "info.json").write_text(json.dumps(info, indent=2))


def completed_run(folder, run_settings):
    # A fresh clone has the tracked CSVs and metadata, but .pt checkpoints
    # are local. We only skip runs with all five artifacts and matching settings.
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
    for name, expected in run_settings.items():
        if info.get(name) != expected:
            return False
    return True


def write_report(out_dir, config, frames, fractions):
    score_rows = []
    for model_type in config["models"]:
        for limit in config["max_tokens"]:
            folder = out_dir / f"{model_type}_{limit}"
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(folder / "predictions_test.csv")
            validation = pd.read_csv(folder / "predictions_validation.csv")
            # The limits change model inputs, not which reviews we score.
            # Check IDs, labels and groups against the original E0 tables.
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
    results.to_csv(out_dir / "test_scores.csv", index=False)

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
    fig.savefig(out_dir / "macro_f1_by_length_and_limit.png", dpi=160)
    plt.close(fig)
    summary_columns = [
        "model", "max_tokens", "macro_f1", "test_truncated_fraction", "train_seconds"
    ]
    summary = results.loc[results["length_group"] == "all", summary_columns]
    print(summary.to_string(index=False))


def main():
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
    out_dir = ROOT / "results" / "e2"
    out_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = ROOT / "data" / "processed"
    frames = {split: pd.read_parquet(processed_dir / f"{split}.parquet") for split in SPLITS}
    split_sizes = [len(frames[split]) for split in SPLITS]
    if split_sizes != [20000, 5000, 25000]:
        raise ValueError("Unexpected E0 split sizes")
    review_ids = pd.concat(frame["review_id"] for frame in frames.values())
    if review_ids.nunique() != 50000:
        raise ValueError("Review IDs overlap between splits")

    # Tokenize each review once and keep its full token list alongside the E0
    # label and length group. Individual loaders apply their own input limit.
    for frame in frames.values():
        frame["tokens"] = [tokenize(text) for text in frame["text_clean"]]

    # Fit one vocabulary on the full training reviews. Otherwise changing
    # the input limit could also change which words the model knows.
    vocab = build_vocab(
        frames["train"]["tokens"],
        min_freq=config["min_token_frequency"],
        max_size=config["vocab_size"],
    )
    vocab_path = out_dir / "vocab.json"
    vocab_path.write_text(
        json.dumps(vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    audit_path = ROOT / "results" / "e0" / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    # Use the same metadata to write new runs and check whether saved runs match.
    run_settings = {
        "config": config,
        "device": str(device),
        "vocab_sha256": hashlib.sha256(vocab_path.read_bytes()).hexdigest(),
        "source_archive_sha256": audit["archive_sha256"],
    }

    # Measure truncation before encoding. Both models see the same cut fraction
    # at a given limit, so compute it once for each split and limit.
    fraction_rows = []
    for limit in config["max_tokens"]:
        for split, frame in frames.items():
            rows = truncation_rows(
                split, frame["tokens"].tolist(), frame["length_group"].tolist(), limit
            )
            fraction_rows.extend(rows)
    fractions = pd.DataFrame(fraction_rows)
    fractions.to_csv(out_dir / "truncation_fractions.csv", index=False)

    all_complete = True
    for model_type, limit in conditions:
        key = f"{model_type}_{limit}"
        folder = out_dir / key
        if completed_run(folder, run_settings) and not args.retrain:
            print(f"Skipping completed {key}", flush=True)
            continue
        if args.only is not None and key != args.only:
            all_complete = False
            continue

        print(f"Training {key} on {device}", flush=True)
        train_model(model_type, limit, frames, vocab, device, folder, run_settings)
        if not completed_run(folder, run_settings):
            raise RuntimeError(f"Incomplete output for {key}")

    # A single-condition run leaves the combined report alone if other
    # conditions still need to run with the same settings.
    if all_complete:
        write_report(out_dir, config, frames, fractions)
    else:
        print("Some conditions remain; the combined E2 report is pending.", flush=True)


if __name__ == "__main__":
    main()
