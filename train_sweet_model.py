#!/usr/bin/env python3
"""
train_sweet_model.py

Train a SWEET‑style sequence tagging model for Nigerian legal GEC.
Uses a lightweight Bi‑LSTM with an embedding layer.
Runs on CPU, suitable for MacBook Air 2013.
"""

import json
import pickle
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import os

# ---------- Configuration ----------
DATA_PATH = "data/model_data/training_data.json"
VOCAB_PATH = "data/model_data/vocab.pkl"
MODEL_SAVE_DIR = "models/sweet"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

EMBED_DIM = 128          # small embedding size
HIDDEN_DIM = 128         # LSTM hidden size
NUM_LAYERS = 2
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
DEV_SPLIT = 0.2          # 20% for dev
SEED = 42

device = torch.device("cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------- Load Data ----------
with open(DATA_PATH, "r", encoding="utf-8") as f:
    examples = json.load(f)

with open(VOCAB_PATH, "rb") as f:
    vocab = pickle.load(f)
    word2idx = vocab["word2idx"]
    idx2word = vocab["idx2word"]

vocab_size = len(word2idx)

# Build tag vocabulary (all possible tags)
tag_counts = Counter()
for ex in examples:
    tag_counts.update(ex["tags"])

# Map each tag to an ID. KEEP=0, DELETE=1, REPLACE_* start from 2.
tag2id = {"KEEP": 0, "DELETE": 1}
id2tag = {0: "KEEP", 1: "DELETE"}
for tag in sorted(tag_counts.keys()):
    if tag.startswith("REPLACE_"):
        tag2id[tag] = len(tag2id)
        id2tag[len(id2tag)] = tag

num_tags = len(tag2id)

# Convert each example to tensors
def encode_example(example):
    token_ids = []
    tag_ids = []
    for token, tag in zip(example["tokens"], example["tags"]):
        token_id = word2idx.get(token, word2idx.get("<UNK>", 0))
        tag_id = tag2id.get(tag, tag2id["KEEP"])   # fallback
        token_ids.append(token_id)
        tag_ids.append(tag_id)
    return torch.tensor(token_ids, dtype=torch.long), torch.tensor(tag_ids, dtype=torch.long)

# Split into train/dev
train_ex, dev_ex = train_test_split(examples, test_size=DEV_SPLIT, random_state=SEED)

class GECDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return encode_example(self.examples[idx])

# Collate function with padding
def collate_fn(batch):
    token_ids, tag_ids = zip(*batch)
    lengths = [len(t) for t in token_ids]
    max_len = max(lengths)
    padded_tokens = torch.zeros(len(batch), max_len, dtype=torch.long)
    padded_tags = torch.full((len(batch), max_len), tag2id["DELETE"], dtype=torch.long)  # pad with DELETE? Better to use -100 for loss ignore.
    # We'll use -100 for ignore in loss, so set to -100.
    padded_tags.fill_(-100)
    for i, (t, tg) in enumerate(batch):
        padded_tokens[i, :len(t)] = t
        padded_tags[i, :len(tg)] = tg
    return padded_tokens, padded_tags, torch.tensor(lengths, dtype=torch.long)

train_dataset = GECDataset(train_ex)
dev_dataset = GECDataset(dev_ex)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ---------- Model ----------
class BiLSTM_Tagger(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, num_tags, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_tags)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths):
        # x: (batch, seq_len)
        emb = self.embedding(x)                     # (batch, seq_len, emb_dim)
        emb = self.dropout(emb)
        # pack padded sequence
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        lstm_out = self.dropout(lstm_out)
        logits = self.fc(lstm_out)                  # (batch, seq_len, num_tags)
        return logits

model = BiLSTM_Tagger(vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, num_tags)
model.to(device)

criterion = nn.CrossEntropyLoss(ignore_index=-100)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ---------- Training Loop ----------
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for tokens, tags, lengths in tqdm(loader, desc="Training"):
        tokens, tags, lengths = tokens.to(device), tags.to(device), lengths.to(device)
        optimizer.zero_grad()
        logits = model(tokens, lengths)
        loss = criterion(logits.permute(0, 2, 1), tags)  # (batch, num_tags, seq)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for tokens, tags, lengths in loader:
            tokens, tags, lengths = tokens.to(device), tags.to(device), lengths.to(device)
            logits = model(tokens, lengths)
            preds = logits.argmax(dim=-1)  # (batch, seq)
            mask = tags != -100
            correct += ((preds == tags) & mask).sum().item()
            total += mask.sum().item()
            # collect for per-class metrics
            all_preds.extend(preds[mask].cpu().numpy())
            all_labels.extend(tags[mask].cpu().numpy())
    acc = correct / total if total > 0 else 0.0
    return acc, np.array(all_preds), np.array(all_labels)

print(f"Training with {len(train_ex)} examples, dev with {len(dev_ex)} examples")
for epoch in range(1, EPOCHS+1):
    loss = train_epoch(model, train_loader, optimizer, criterion)
    dev_acc, _, _ = evaluate(model, dev_loader)
    print(f"Epoch {epoch:2d} | Loss: {loss:.4f} | Dev Acc: {dev_acc:.4f}")

# ---------- Final Evaluation ----------
final_acc, preds, labels = evaluate(model, dev_loader)
print(f"\nFinal Dev Accuracy: {final_acc:.4f}")

# Per-class precision/recall
from sklearn.metrics import classification_report
# map ids to tag names for report
target_names = [id2tag[i] for i in range(num_tags)]
# we only have some tags in dev, so subset
unique_labels = set(labels)
filtered_names = [id2tag[i] for i in sorted(unique_labels)]
print("\nClassification Report (per tag):")
print(classification_report(labels, preds, labels=sorted(unique_labels), target_names=filtered_names, zero_division=0))

# ---------- Save Model ----------
model_save_path = os.path.join(MODEL_SAVE_DIR, "sweet_model.pt")
torch.save({
    'model_state_dict': model.state_dict(),
    'tag2id': tag2id,
    'id2tag': id2tag,
    'vocab_size': vocab_size,
    'embed_dim': EMBED_DIM,
    'hidden_dim': HIDDEN_DIM,
    'num_layers': NUM_LAYERS,
    'num_tags': num_tags
}, model_save_path)
print(f"\nModel saved to {model_save_path}")

# ---------- Example Correction ----------
def predict_correction(model, token_ids, lengths):
    model.eval()
    with torch.no_grad():
        # token_ids: (seq_len,) -> add batch dim -> (1, seq_len)
        # lengths: (1,) -> already correct shape
        logits = model(token_ids.unsqueeze(0), lengths)
        pred_tags = logits.argmax(dim=-1).squeeze(0)   # (seq_len,)
    return pred_tags

# Pick a random dev example
idx = np.random.randint(len(dev_ex))
example = dev_ex[idx]
tokens = example["tokens"]
erroneous = example["erroneous"]
correct = example["correct"]

token_ids = torch.tensor([word2idx.get(t, 0) for t in tokens], dtype=torch.long)
lengths = torch.tensor([len(tokens)], dtype=torch.long)   # shape (1,)

pred_tags = predict_correction(model, token_ids, lengths)

# Build corrected sentence
corrected_tokens = []
for token, tag_id in zip(tokens, pred_tags):
    tag = id2tag[tag_id.item()]
    if tag == "KEEP":
        corrected_tokens.append(token)
    elif tag == "DELETE":
        continue
    elif tag.startswith("REPLACE_"):
        repl = tag[len("REPLACE_"):]
        corrected_tokens.append(repl)
    else:
        corrected_tokens.append(token)  # fallback

corrected = " ".join(corrected_tokens)
print("\n--- Example Correction ---")
print("Original (erroneous):", erroneous)
print("Predicted correction: ", corrected)
print("Actual correct:       ", correct)