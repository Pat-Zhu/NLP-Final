# E1: train the LSTM or GRU
# python scripts/run_e1_rnn.py lstm
# python scripts/run_e1_rnn.py gru
# (an optional 2nd number changes the token limit, for E2 later: python scripts/run_e1_rnn.py lstm 512)
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import macro_f1, scores_by_group
from src.rnn import RNNClassifier, ReviewDataset, build_vocab, collate, encode, tokenize

RNN_TYPE = sys.argv[1]  # "lstm" or "gru"
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 256  # E1 uses 256

# settings (same for lstm and gru)
EMBED_DIM = 128
HIDDEN = 128
DROPOUT = 0.3
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 8
PATIENCE = 2  # stop if val macro f1 doesn't improve for 2 epochs in a row
SEED = 42
DEVICE = "cpu"  # tried mps on my mac and it was about 2x slower than cpu for this model

assert RNN_TYPE in ["lstm", "gru"]
if MAX_TOKENS == 256:
    out_dir = ROOT / "results" / "e1" / RNN_TYPE
else:
    out_dir = ROOT / "results" / "e2" / f"{RNN_TYPE}_{MAX_TOKENS}"
out_dir.mkdir(parents=True, exist_ok=True)

# same seed every run
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
val = pd.read_parquet(ROOT / "data" / "processed" / "validation.parquet")
test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")

# tokenize, then vocab from train only
train_tokens = [tokenize(t) for t in train["text_clean"]]
val_tokens = [tokenize(t) for t in val["text_clean"]]
test_tokens = [tokenize(t) for t in test["text_clean"]]
stoi = build_vocab(train_tokens)
print("vocab size:", len(stoi))

# how many reviews get cut off by the token limit
for name, toks in [("train", train_tokens), ("val", val_tokens), ("test", test_tokens)]:
    cut = np.mean([len(t) > MAX_TOKENS for t in toks])
    print(f"{name}: {cut:.1%} of reviews longer than {MAX_TOKENS} tokens")

train_data = ReviewDataset([encode(t, stoi, MAX_TOKENS) for t in train_tokens], train["label"].tolist())
val_data = ReviewDataset([encode(t, stoi, MAX_TOKENS) for t in val_tokens], val["label"].tolist())
test_data = ReviewDataset([encode(t, stoi, MAX_TOKENS) for t in test_tokens], test["label"].tolist())

g = torch.Generator().manual_seed(SEED)  # so the shuffle order is the same every run
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, generator=g)
# no shuffle for val/test so predictions stay in the same order as the dataframe
val_loader = DataLoader(val_data, batch_size=128, shuffle=False, collate_fn=collate)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False, collate_fn=collate)

model = RNNClassifier(len(stoi), RNN_TYPE, EMBED_DIM, HIDDEN, dropout=DROPOUT).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.BCEWithLogitsLoss()
print("number of parameters:", sum(p.numel() for p in model.parameters()))


def predict(loader):
    # returns P(positive) for every review in the loader
    model.eval()
    probs = []
    with torch.no_grad():
        for x, lengths, _ in loader:
            probs.append(torch.sigmoid(model(x.to(DEVICE), lengths)).cpu().numpy())
    return np.concatenate(probs)


# training
history = []
best_f1, best_epoch, best_state = -1, 0, None
bad_epochs = 0
start = time.time()
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for x, lengths, y in train_loader:
        logits = model(x.to(DEVICE), lengths)
        loss = loss_fn(logits, y.to(DEVICE))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # rnns can blow up, so clip the gradients
        optimizer.step()
        total += loss.item() * len(y)  # loss is a batch average, so multiply back by batch size

    # check val after every epoch, this is the only thing used to pick the epoch
    val_pred = (predict(val_loader) >= 0.5).astype(int)
    val_f1 = macro_f1(val["label"], val_pred)
    train_loss = total / len(train_data)
    history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_f1})
    elapsed = time.time() - start
    print(f"Epoch {epoch}/{MAX_EPOCHS}  loss: {train_loss:.4f}  val macro f1: {val_f1:.4f}  ({elapsed:.0f}s)")

    if val_f1 > best_f1:
        best_f1, best_epoch = val_f1, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}  # copy, otherwise it keeps changing
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("no improvement, stopping early")
            break
train_seconds = time.time() - start
pd.DataFrame(history).to_csv(out_dir / "training_log.csv", index=False)
print("best epoch:", best_epoch, f"(val macro f1 {best_f1:.4f})")

# go back to the best epoch and predict val + test
model.load_state_dict(best_state)
torch.save(best_state, out_dir / "best_model.pt")  # *.pt is in .gitignore, kept for E3
for name, df, loader in [("validation", val, val_loader), ("test", test, test_loader)]:
    out = df[["review_id", "label", "length_group"]].copy()
    out["prob"] = predict(loader)
    out["pred"] = (out["prob"] >= 0.5).astype(int)
    out.to_csv(out_dir / f"predictions_{name}.csv", index=False)
    if name == "test":
        test_pred = out

for r in scores_by_group(test_pred):
    print(f"test {r['length_group']:<6} acc={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f}")

info = {"rnn_type": RNN_TYPE, "max_tokens": MAX_TOKENS, "best_epoch": best_epoch, "val_macro_f1": best_f1,
        "train_seconds": train_seconds, "vocab_size": len(stoi), "embed_dim": EMBED_DIM, "hidden": HIDDEN,
        "dropout": DROPOUT, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE, "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE, "seed": SEED}
(out_dir / "info.json").write_text(json.dumps(info, indent=2))
