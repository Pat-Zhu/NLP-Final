# E2: lstm and gru with 128 / 256 / 512 tokens (add "report" to skip training)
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
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import macro_f1, scores_by_group
from src.rnn import RNNClassifier, ReviewDataset, build_vocab, collate, encode, tokenize
from src.truncation import check_matched_predictions, truncation_rows

# settings (same as E1, only the token limit changes)
MODELS = ["lstm", "gru"]
MAX_TOKENS = [128, 256, 512]
SEED = 42
VOCAB_SIZE = 30000
MIN_FREQ = 2  # words seen only once become <unk>
EMBED_DIM = 128
HIDDEN = 128
BIDIRECTIONAL = True
DROPOUT = 0.3
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 8
PATIENCE = 2  # stop after 2 epochs without improvement
GRAD_CLIP = 1.0  # rnns can blow up, so clip the gradients
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # we used an RTX 4070

# python scripts/run_e2.py report -> skip training, only redo the tables and plot
REPORT_ONLY = len(sys.argv) > 1 and sys.argv[1] == "report"

# saved with the results
CONFIG = {
    "models": MODELS, "max_tokens": MAX_TOKENS, "seed": SEED, "vocab_size": VOCAB_SIZE,
    "min_token_frequency": MIN_FREQ, "embedding_dim": EMBED_DIM, "hidden_size": HIDDEN,
    "bidirectional": BIDIRECTIONAL, "dropout": DROPOUT, "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE, "optimizer": "Adam", "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
    "gradient_clip": GRAD_CLIP, "selection_metric": "validation_macro_f1",
    "truncation_side": "head",  # keep the start of the review
}

out_dir = ROOT / "results" / "e2"
out_dir.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    # python, numpy and torch each have their own random state
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # so the gpu gives the same result every run
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def now():
    # wait for the gpu before timing
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def make_loader(frame, vocab, limit, batch_size, seed=None):
    # keeps the first `limit` tokens
    encoded = [encode(tokens, vocab, limit) for tokens in frame["tokens"]]
    dataset = ReviewDataset(encoded, frame["label"].tolist())
    if seed is None:
        # val/test: no shuffle
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    g = torch.Generator().manual_seed(seed)  # same shuffle order every run
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate, generator=g)


@torch.no_grad()
def predict(model, loader):
    # P(positive) for every review
    model.eval()
    probs = []
    for x, lengths, _ in loader:
        probs.append(torch.sigmoid(model(x.to(DEVICE), lengths)).cpu().numpy())
    return np.concatenate(probs)


def train_one(model_type, limit, frames, vocab, folder, extra_info):
    # same seed for every run
    set_seed(SEED)
    train_loader = make_loader(frames["train"], vocab, limit, BATCH_SIZE, seed=SEED)
    # val/test get a bigger batch, they are only predicted
    eval_loaders = {split: make_loader(frames[split], vocab, limit, 128) for split in ["validation", "test"]}

    # same model class as E1
    model = RNNClassifier(len(vocab), model_type, EMBED_DIM, HIDDEN,
                          bidirectional=BIDIRECTIONAL, dropout=DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()

    history = []  # one row per epoch, saved as training_log.csv
    best_f1, best_epoch, best_state = -1, 0, None
    bad_epochs = 0
    start = now()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0
        for x, lengths, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(DEVICE), lengths), y.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            total_loss += loss.item() * len(y)  # loss is a batch average, so multiply back by batch size

        # pick the epoch with val macro f1
        val_pred = (predict(model, eval_loaders["validation"]) >= 0.5).astype(int)
        val_f1 = macro_f1(frames["validation"]["label"], val_pred)
        history.append({"epoch": epoch, "train_loss": total_loss / len(frames["train"]),
                        "validation_macro_f1": val_f1, "elapsed_seconds": now() - start})
        print(f"{folder.name} | Epoch {epoch} | Val F1: {val_f1:.4f}", flush=True)

        if val_f1 > best_f1:  # a tie keeps the earlier epoch
            best_f1, best_epoch = val_f1, epoch
            # copy, otherwise it keeps changing
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:  # early stopping
                break
    train_seconds = now() - start

    # predict with the best epoch
    model.load_state_dict(best_state)
    folder.mkdir(exist_ok=True)
    torch.save(best_state, folder / "best_model.pt")  # not in git
    pd.DataFrame(history).to_csv(folder / "training_log.csv", index=False)

    # save val and test predictions (ids + prob + pred, no text)
    inference_seconds = {}
    for split, loader in eval_loaders.items():
        t = now()
        probs = predict(model, loader)
        inference_seconds[split] = now() - t
        out = frames[split][["review_id", "label", "length_group"]].copy()
        out["prob"] = probs
        out["pred"] = (probs >= 0.5).astype(int)
        check_matched_predictions(frames[split], out)  # same order as the E0 table
        out.to_csv(folder / f"predictions_{split}.csv", index=False)

    # write down what this run used, so it can be checked later
    info = {"model": model_type, "max_tokens": limit, "best_epoch": best_epoch, "validation_macro_f1": best_f1,
            "train_seconds": train_seconds, "inference_seconds": inference_seconds, "vocab_size": len(vocab),
            **extra_info, "seed": SEED, "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else platform.processor(),
            "torch_version": torch.__version__, "python_version": platform.python_version(), "config": CONFIG}
    (folder / "info.json").write_text(json.dumps(info, indent=2))


# 1) load and tokenize
frames = {s: pd.read_parquet(ROOT / "data" / "processed" / f"{s}.parquet") for s in ["train", "validation", "test"]}
assert [len(f) for f in frames.values()] == [20000, 5000, 25000], "run E0 first"
# tokenize once here, each run cuts the tokens to its own limit
for frame in frames.values():
    frame["tokens"] = [tokenize(text) for text in frame["text_clean"]]

# 2) one vocab for all 6 runs
# built from the full train reviews, so the 6 runs only differ in the limit
vocab = build_vocab(frames["train"]["tokens"], min_freq=MIN_FREQ, max_size=VOCAB_SIZE)
vocab_path = out_dir / "vocab.json"
vocab_path.write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
# save the settings too
(out_dir / "config_snapshot.json").write_text(json.dumps(CONFIG, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# 3) how many reviews get cut
# same for lstm and gru, so only computed once
fraction_rows = []
for limit in MAX_TOKENS:
    for split, frame in frames.items():
        fraction_rows += truncation_rows(split, frame["tokens"].tolist(), frame["length_group"].tolist(), limit)
fractions = pd.DataFrame(fraction_rows)
fractions.to_csv(out_dir / "truncation_fractions.csv", index=False)

# 4) train the 6 runs
if not REPORT_ONLY:
    # hashes of the vocab and the data archive go into every info.json
    audit = json.loads((ROOT / "results" / "e0" / "audit.json").read_text(encoding="utf-8"))
    extra_info = {"vocab_sha256": hashlib.sha256(vocab_path.read_bytes()).hexdigest(),
                  "source_archive_sha256": audit["archive_sha256"]}
    # each run resets the seed, so the order of the runs doesn't matter
    for model_type in MODELS:
        for limit in MAX_TOKENS:
            print(f"Training {model_type}_{limit} on {DEVICE}", flush=True)
            train_one(model_type, limit, frames, vocab, out_dir / f"{model_type}_{limit}", extra_info)

# 5) scores from the saved predictions
score_rows = []
for model_type in MODELS:
    for limit in MAX_TOKENS:
        folder = out_dir / f"{model_type}_{limit}"
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        test_pred = pd.read_csv(folder / "predictions_test.csv")
        # make sure every run scored the same reviews as E0
        check_matched_predictions(frames["test"], test_pred)
        check_matched_predictions(frames["validation"], pd.read_csv(folder / "predictions_validation.csv"))
        for r in scores_by_group(test_pred):
            score_rows.append({"model": model_type, "max_tokens": limit, **r, "best_epoch": info["best_epoch"],
                               "train_seconds": info["train_seconds"],
                               "test_inference_seconds": info["inference_seconds"]["test"]})
results = pd.DataFrame(score_rows)
# add the % of test reviews cut by each limit
test_fractions = fractions[fractions["split"] == "test"][["max_tokens", "length_group", "truncated_fraction"]]
results = results.merge(test_fractions, on=["max_tokens", "length_group"], how="left")
results = results.rename(columns={"truncated_fraction": "test_truncated_fraction"})
results.to_csv(out_dir / "test_scores.csv", index=False)

# 6) plot
# one panel per model, one line per token limit
groups = ["short", "medium", "long"]
fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 4.5), sharey=True, squeeze=False)
for ax, model_type in zip(axes[0], MODELS):
    for limit in MAX_TOKENS:
        part = results[(results["model"] == model_type) & (results["max_tokens"] == limit)].set_index("length_group")
        ax.plot(groups, part.loc[groups, "macro_f1"], marker="o", label=f"{limit} tokens")
    ax.set_title(model_type.upper())
    ax.set_xlabel("Review Length Group")
    ax.legend()
axes[0, 0].set_ylabel("Test Macro F1")
fig.suptitle("E2: Input Limit and Review Length")
fig.tight_layout()
fig.savefig(out_dir / "macro_f1_by_length_and_limit.png", dpi=160)
plt.close(fig)

# overall scores in the terminal
summary = results[results["length_group"] == "all"]
print(summary[["model", "max_tokens", "macro_f1", "test_truncated_fraction", "train_seconds"]].to_string(index=False))
