import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

DEVICE = torch.device("cpu")


def normalize(x, mean, std):
    return (x - mean) / std


def augment(x):
    # x: (B, 1, F, T)
    if torch.rand(1).item() < 0.5:
        x = x + 0.01 * torch.randn_like(x)
    if torch.rand(1).item() < 0.5:
        x = x * (0.8 + 0.4 * torch.rand(1).item())
    if torch.rand(1).item() < 0.5:
        shift = int(torch.randint(-20, 21, (1,)).item())
        x = torch.roll(x, shifts=shift, dims=-1)
    if torch.rand(1).item() < 0.5:
        f = x.shape[2]
        w = int(torch.randint(0, max(1, f // 10), (1,)).item())
        f0 = int(torch.randint(0, max(1, f - w + 1), (1,)).item())
        x[:, :, f0:f0 + w, :] = 0.0
    if torch.rand(1).item() < 0.5:
        t = x.shape[3]
        w = int(torch.randint(0, max(1, t // 10), (1,)).item())
        t0 = int(torch.randint(0, max(1, t - w + 1), (1,)).item())
        x[:, :, :, t0:t0 + w] = 0.0
    return x


def loss_function(z1, z2, temperature=0.1): # Normalized Temperature-Scaled Cross-Entropy
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e9)
    pos = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(0, batch_size)]).to(z.device)
    return F.cross_entropy(sim, pos)


class TinyWhaleCNN(nn.Module):
    def __init__(self, embed_dim=64, proj_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed = nn.Linear(64, embed_dim)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.register_buffer("mean", torch.tensor(0.0))
        self.register_buffer("std", torch.tensor(1.0))

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x).flatten(1)
        z = F.normalize(self.embed(x), dim=1)
        p = F.normalize(self.projector(z), dim=1)
        return z, p

    def contrastive_train(self, X_train, epochs=15, batch_size=16, lr=1e-3, temperature=0.1):
        self.mean = X_train.mean()
        self.std = X_train.std().clamp_min(1e-6)

        loader = DataLoader(TensorDataset(X_train.float()), batch_size=batch_size, shuffle=True, drop_last=True)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        self.train()
        for epoch in range(epochs):
            total_loss = 0.0
            steps = 0
            for (xb,) in loader:
                xb = normalize(xb.unsqueeze(1).to(DEVICE), self.mean, self.std)
                x1 = augment(xb)
                x2 = augment(xb.clone())
                _, p1 = self(x1)
                _, p2 = self(x2)
                loss = loss_function(p1, p2, temperature=temperature)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                steps += 1
            print(f"CNN TRAINING ========= epoch {epoch+1}/{epochs} loss {total_loss/max(steps,1):.4f}")

    @torch.no_grad()
    def encode(self, X, batch_size=64):
        self.eval()
        loader = DataLoader(TensorDataset(X.float()), batch_size=batch_size)
        embeddings = []
        for (xb,) in loader:
            xb = normalize(xb.unsqueeze(1).to(DEVICE), self.mean, self.std)
            z, _ = self(xb)
            embeddings.append(z.cpu())
        return torch.cat(embeddings)

    @torch.no_grad()
    def test(self, X_train, y_train, X_test, y_test):
        train_emb = self.encode(X_train)
        test_emb = self.encode(X_test)
        y_train = y_train.long()
        y_test = y_test.long()

        labels = torch.unique(y_train)
        prototypes = []
        proto_labels = []
        for label in labels:
            prototypes.append(train_emb[y_train == label].mean(dim=0))
            proto_labels.append(label)
        prototypes = F.normalize(torch.stack(prototypes), dim=1)
        proto_labels = torch.stack(proto_labels)

        pred = proto_labels[(test_emb @ prototypes.T).argmax(dim=1)]
        acc = (pred == y_test).float().mean().item()
        print(f"test accuracy: {acc:.4f}")
        return acc
