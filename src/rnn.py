# tokenizer, vocab and the LSTM/GRU model for E1 (also reused for E2)
import re
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import Dataset

PAD = 0  # index for padding
UNK = 1  # index for words not in the vocab

# words (keeping things like "don't" together) plus ! and ?
# not removing stop words because "not" / "no" matter a lot for sentiment
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def build_vocab(token_lists, min_freq=2, max_size=30000):
    # only call this on the TRAINING reviews
    counts = Counter()
    for tokens in token_lists:
        counts.update(tokens)
    # most frequent first, ties broken alphabetically so it's the same every run
    words = [w for w, c in counts.items() if c >= min_freq]
    words.sort(key=lambda w: (-counts[w], w))
    words = words[: max_size - 2]  # leave room for <pad> and <unk>
    stoi = {"<pad>": PAD, "<unk>": UNK}
    for w in words:
        stoi[w] = len(stoi)
    return stoi


def encode(tokens, stoi, max_tokens):
    # keep only the first max_tokens words, unknown words -> UNK
    ids = [stoi.get(t, UNK) for t in tokens[:max_tokens]]
    if len(ids) == 0:
        ids = [UNK]  # packing breaks on length 0 (E0 says no empty reviews, this is just in case)
    return ids


class ReviewDataset(Dataset):
    def __init__(self, encoded, labels):
        self.x = [torch.tensor(ids) for ids in encoded]
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    # reviews have different lengths, so pad them and remember the real lengths
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    x = pad_sequence(xs, batch_first=True, padding_value=PAD)
    return x, lengths, torch.stack(ys)


class RNNClassifier(nn.Module):
    # embedding -> lstm or gru -> last hidden state -> 1 logit
    # lstm and gru use this same class so the only difference is the rnn layer
    def __init__(self, vocab_size, rnn_type, embed_dim=128, hidden=128, bidirectional=True, dropout=0.3):
        super().__init__()
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=bidirectional)
        else:
            self.rnn = nn.GRU(embed_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        out_dim = hidden * 2 if bidirectional else hidden
        self.fc = nn.Linear(out_dim, 1)
        # no sigmoid here, BCEWithLogitsLoss does it

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))  # (B, T, embed_dim)
        # packing so the padding at the end doesn't change the last hidden state
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.rnn_type == "lstm":
            h = h[0]  # lstm gives (h, c), we only want h
        # h is (num_directions, B, hidden)
        if self.bidirectional:
            h = torch.cat([h[-2], h[-1]], dim=1)  # last forward + last backward
        else:
            h = h[-1]
        return self.fc(self.dropout(h)).squeeze(1)  # (B,)
