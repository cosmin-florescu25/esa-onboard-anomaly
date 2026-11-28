# Plot z-scores of the 6 channels around a labelled event.
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("data/processed")
X = np.load(P / "X.npy", mmap_mode="r")
times = np.load(P / "times.npy")
train_idx = np.load(P / "train_idx.npy")
from prepare import W

rows = train_idx + W - 1
mu, sigma = X[rows].mean(axis=0), X[rows].std(axis=0)

t0, t1 = np.datetime64("2009-10-13T06:40"), np.datetime64("2009-10-13T21:33")   # id_138
pad = np.timedelta64(12, "h")
i0, i1 = np.searchsorted(times, t0 - pad), np.searchsorted(times, t1 + pad)

z = (X[i0:i1] - mu) / sigma
fig, axes = plt.subplots(6, 1, figsize=(14, 10), sharex=True)
for c, ax in enumerate(axes):
    ax.plot(times[i0:i1], z[:, c], lw=0.5)
    ax.axvspan(t0, t1, color="red", alpha=0.2)
    ax.axhline(3, ls="--", c="gray", lw=0.5); ax.axhline(-3, ls="--", c="gray", lw=0.5)
    ax.set_ylabel(f"ch{41 + c}")
axes[0].set_title("id_138: z-score per channel (red = labelled anomaly)")
fig.tight_layout()
fig.savefig("results/figures/id_138.png", dpi=150)
print("saved results/figures/id_138.png")