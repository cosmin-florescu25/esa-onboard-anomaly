# One-orbit MLP autoencoder: trained on nominal windows, score = reconstruction error.
from pathlib import Path
import numpy as np
import torch
from torch import nn
from prepare import W

P = Path("data/processed")
N_CH = 6
torch.manual_seed(0)
np.random.seed(0)


def get_windows(Z, idx):
    # Cut the windows starting at rows idx -> array of shape (len(idx), W * N_CH).
    rows = idx[:, None] + np.arange(W)
    return Z[rows].reshape(len(idx), W * N_CH)

class AE(nn.Module):
    # 1152 -> 64 -> 16 -> 64 -> 1152 fully connected autoencoder.
    def __init__(self, n_in=W * N_CH, hidden=64, code=16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, code))
        self.decoder = nn.Sequential(nn.Linear(code, hidden), nn.ReLU(), nn.Linear(hidden, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))


if __name__ == "__main__":
    X = np.load(P / "X.npy")
    train_idx = np.load(P / "train_idx.npy")

    # Same normalisation as the baseline: per-channel z-score from nominal training rows

    rows = train_idx + W - 1
    mu = np.mean(X[rows], axis = 0)
    sigma = np.std(X[rows], axis = 0)
    
    Z = ((X - mu) / sigma).astype(np.float32)
    del X

    # Hold out the last 10% of training windows (in time) to check for overfitting
    
    split = int(len(train_idx) * 0.9)
    tr_idx = train_idx[:split]
    ho_idx = train_idx[split:]

    assert not np.isnan(get_windows(Z, train_idx[:5000])).any(), "NaN in training windows!"

    x_ho = torch.from_numpy(get_windows(Z, ho_idx))

    model = AE()

    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    BATCH, EPOCHS = 512, 10

    for epoch in range(EPOCHS):
        model.train()
        perm = np.random.permutation(tr_idx)          # shuffle training windows each epoch
        total = 0.0
        for i in range(0, len(perm), BATCH):
            xb = torch.from_numpy(get_windows(Z, perm[i : i + BATCH]))
            loss = loss_fn(model.forward(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():                     
            ho_loss = loss_fn(model.forward(x_ho), x_ho).item()
        print(f"epoch {epoch + 1:2d}  train loss {total / len(tr_idx):.4f}  holdout loss {ho_loss:.4f}")

    torch.save({"model": model.state_dict(), "mu": mu, "sigma": sigma}, P / "ae.pt")
    print("saved", P / "ae.pt")