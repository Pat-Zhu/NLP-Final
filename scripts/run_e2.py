"""Train the matched LSTM/GRU input-length conditions and report E2 results."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import macro_f1, scores_by_group  # noqa: E402
from src.rnn import RNNClassifier, ReviewDataset, build_vocab, collate, encode, tokenize  # noqa: E402
from src.truncation import check_matched_predictions, truncation_rows  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(tokens, labels, vocab, limit, batch_size, shuffle, seed):
    dataset = ReviewDataset([encode(item, vocab, limit) for item in tokens], labels)
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        collate_fn=collate, generator=generator)
    return loader


def predict(model, loader, device):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for x, lengths, _ in loader:
            logits = model(x.to(device), lengths)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)


def train_condition(model_type, limit, frames, tokens, vocab, config, device, out_dir, source_hash, vocab_hash):
    seed_everything(config["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(tokens["train"], frames["train"]["label"].tolist(), vocab, limit,
                               config["batch_size"], True, config["seed"])
    val_loader = make_loader(tokens["validation"], frames["validation"]["label"].tolist(), vocab, limit,
                             128, False, config["seed"])
    test_loader = make_loader(tokens["test"], frames["test"]["label"].tolist(), vocab, limit,
                              128, False, config["seed"])

    model = RNNClassifier(len(vocab), model_type, config["embedding_dim"], config["hidden_size"],
                          bidirectional=config["bidirectional"], dropout=config["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss()
    best_f1, best_epoch, best_state, bad_epochs = -1.0, 0, None, 0
    history = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total_loss = 0.0
        for x, lengths, labels in train_loader:
            logits = model(x.to(device), lengths)
            loss = loss_fn(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            total_loss += loss.item() * len(labels)
        val_probability = predict(model, val_loader, device)
        val_f1 = macro_f1(frames["validation"]["label"], (val_probability >= 0.5).astype(int))
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        history.append({"epoch": epoch, "train_loss": total_loss / len(frames["train"]),
                        "validation_macro_f1": val_f1, "elapsed_seconds": elapsed})
        pd.DataFrame(history).to_csv(out_dir / "training_log.csv", index=False)
        print(f"{model_type}_{limit} epoch {epoch}: val macro F1={val_f1:.4f}, elapsed={elapsed:.1f}s", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config["patience"]:
                break
    if best_state is None:
        raise RuntimeError("No checkpoint was selected")
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best_model.pt")

    inference_seconds = {}
    for split, loader in (("validation", val_loader), ("test", test_loader)):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        probability = predict(model, loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_seconds[split] = time.perf_counter() - start
        result = frames[split][["review_id", "label", "length_group"]].copy()
        result["prob"] = probability
        result["pred"] = (probability >= 0.5).astype(int)
        result.to_csv(out_dir / f"predictions_{split}.csv", index=False)

    info = {"model": model_type, "max_tokens": limit, "best_epoch": best_epoch,
            "validation_macro_f1": best_f1, "train_seconds": train_seconds,
            "inference_seconds": inference_seconds, "vocab_size": len(vocab),
            "vocab_sha256": vocab_hash, "source_archive_sha256": source_hash,
            "seed": config["seed"], "device": str(device), "device_name":
            torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
            "torch_version": torch.__version__, "python_version": platform.python_version(),
            "config": config}
    write_json(out_dir / "info.json", info)


def report(config, frames, out_root):
    reference = None
    score_rows = []
    fractions = pd.read_csv(out_root / "truncation_fractions.csv")
    for model_type in config["models"]:
        for limit in config["max_tokens"]:
            key = f"{model_type}_{limit}"
            folder = out_root / key
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(folder / "predictions_test.csv")
            check_matched_predictions(frames["test"], predictions)
            check_matched_predictions(frames["validation"],
                                      pd.read_csv(folder / "predictions_validation.csv"))
            if reference is not None:
                check_matched_predictions(reference, predictions)
            reference = predictions
            for score in scores_by_group(predictions):
                group = score["length_group"]
                fraction = fractions.loc[(fractions["split"] == "test") &
                                         (fractions["max_tokens"] == limit) &
                                         (fractions["length_group"] == group), "truncated_fraction"].iloc[0]
                score_rows.append({"model": model_type, "max_tokens": limit, **score,
                                   "test_truncated_fraction": fraction,
                                   "train_seconds": info["train_seconds"],
                                   "test_inference_seconds": info["inference_seconds"]["test"]})
    scores = pd.DataFrame(score_rows)
    scores.to_csv(out_root / "test_scores.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for axis, model_type in zip(axes, config["models"], strict=True):
        for limit in config["max_tokens"]:
            subset = scores.loc[(scores["model"] == model_type) &
                                (scores["max_tokens"] == limit)].set_index("length_group")
            axis.plot(["short", "medium", "long"],
                      subset.loc[["short", "medium", "long"], "macro_f1"],
                      marker="o", label=f"{limit} tokens")
        axis.set(title=model_type.upper(), xlabel="Review length group")
        axis.legend()
    axes[0].set_ylabel("Test Macro F1")
    fig.suptitle("E2: Input limit and review length")
    fig.tight_layout()
    fig.savefig(out_root / "macro_f1_by_length_and_limit.png", dpi=160)
    plt.close(fig)
    print(scores.loc[scores["length_group"] == "all",
                     ["model", "max_tokens", "macro_f1", "test_truncated_fraction", "train_seconds"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "truncation.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--only", help="Run one condition, such as lstm_128; useful when resuming")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["optimizer"] != "Adam" or config["truncation_side"] != "head":
        raise ValueError("This script implements the E1 Adam optimizer and head truncation")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    device = torch.device(device_name)
    out_root = ROOT / "results" / "e2"
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(out_root / "config_snapshot.json", config)
    source_hash = json.loads((ROOT / "results" / "e0" / "audit.json").read_text(encoding="utf-8"))["archive_sha256"]
    frames = {name: pd.read_parquet(ROOT / "data" / "processed" / f"{name}.parquet")
              for name in ("train", "validation", "test")}
    if tuple(len(frames[name]) for name in ("train", "validation", "test")) != (20000, 5000, 25000):
        raise ValueError("Unexpected E0 split sizes")
    if len(set().union(*(set(frame["review_id"]) for frame in frames.values()))) != 50000:
        raise ValueError("Review IDs overlap between splits")
    tokens = {name: [tokenize(text) for text in frame["text_clean"]] for name, frame in frames.items()}
    vocab = build_vocab(tokens["train"], min_freq=config["min_token_frequency"],
                        max_size=config["vocab_size"])
    vocab_path = out_root / "vocab.json"
    write_json(vocab_path, vocab)
    vocab_hash = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
    fractions = [row for limit in config["max_tokens"] for split in ("train", "validation", "test")
                 for row in truncation_rows(split, tokens[split], frames[split]["length_group"].tolist(), limit)]
    pd.DataFrame(fractions).to_csv(out_root / "truncation_fractions.csv", index=False)

    conditions = [(model_type, limit) for model_type in config["models"] for limit in config["max_tokens"]]
    if args.only and args.only not in {f"{model}_{limit}" for model, limit in conditions}:
        parser.error("--only must identify one configured condition")
    completed = {}
    for model_type, limit in conditions:
        key = f"{model_type}_{limit}"
        folder = out_root / key
        complete = all((folder / name).exists() for name in
                       ("info.json", "best_model.pt", "training_log.csv", "predictions_validation.csv", "predictions_test.csv"))
        if complete:
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            complete = info.get("config") == config and info.get("vocab_sha256") == vocab_hash and \
                       info.get("source_archive_sha256") == source_hash and info.get("device") == str(device)
        if complete:
            print(f"Skipping completed {key}", flush=True)
        elif args.only is None or args.only == key:
            print(f"Training {key} on {device}", flush=True)
            train_condition(model_type, limit, frames, tokens, vocab, config, device, folder, source_hash, vocab_hash)
            complete = True
        completed[key] = complete
    if all(completed.values()):
        report(config, frames, out_root)
    else:
        print("Some conditions remain; the combined E2 report is pending.", flush=True)


if __name__ == "__main__":
    main()
