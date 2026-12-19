import os
import tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import bacpipe

DEVICE = torch.device("cpu")


def normalize(x, mean, std):
    return (x - mean) / std


def _write_temp_audio(sample):
    audio_bytes = sample["audio"]["bytes"]
    path_hint = sample["audio"].get("path") or "clip.wav"
    suffix = os.path.splitext(path_hint)[1] or ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        return tmp.name


def _embed_sample(sample, embedder):
    tmp_path = _write_temp_audio(sample)
    try:
        embeddings = embedder.get_embeddings_from_model(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings[None, :]
    return torch.from_numpy(embeddings)


def build_perch_embeddings(dataset, model_name="perch_v2"):
    bacpipe.ensure_models_exist(model_names=[model_name])
    embedder = bacpipe.Embedder(model_name=model_name)
    X, y = [], []

    for i in range(dataset.num_rows):
        sample = dataset[i]
        embeddings = _embed_sample(sample, embedder)
        if embeddings.numel() == 0:
            continue
        X.append(embeddings)
        y += [sample["label"]] * embeddings.shape[0]

    return torch.cat(X, dim=0), torch.tensor(y, dtype=torch.long)


class PerchClassifier(nn.Module):
    def __init__(self, embed_dim, num_classes):
        super().__init__()
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.register_buffer("mean", torch.zeros(embed_dim))
        self.register_buffer("std", torch.ones(embed_dim))
        self.register_buffer("classes", torch.arange(num_classes))

    def forward(self, x):
        x = normalize(x, self.mean, self.std)
        return self.classifier(x)

    def _map_labels(self, labels):
        label_to_idx = {label.item(): idx for idx, label in enumerate(self.classes)}
        return torch.tensor([label_to_idx[v.item()] for v in labels], dtype=torch.long)

    def train_classifier(self, X_train, y_train, epochs=15, batch_size=64, lr=1e-2):
        self.mean = X_train.float().mean(dim=0)
        self.std = X_train.float().std(dim=0).clamp_min(1e-6)
        self.classes = torch.unique(y_train.long())

        y_mapped = self._map_labels(y_train)
        loader = DataLoader(
            TensorDataset(X_train.float(), y_mapped),
            batch_size=batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        self.train()
        for epoch in range(epochs):
            total_loss = 0.0
            steps = 0
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = self(xb)
                loss = F.cross_entropy(logits, yb)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                steps += 1
            print(f"PERCH TRAINING ========= epoch {epoch+1}/{epochs} loss {total_loss/max(steps, 1):.4f}")

    @torch.no_grad()
    def test(self, X_test, y_test):
        self.eval()
        logits = self(X_test.float().to(DEVICE)).cpu()
        pred_indices = logits.argmax(dim=1)
        preds = self.classes[pred_indices]
        acc = (preds == y_test.long()).float().mean().item()
        print(f"test accuracy: {acc:.4f}")
        return acc