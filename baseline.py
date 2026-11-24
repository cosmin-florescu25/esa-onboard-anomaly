from pathlib import Path
import numpy as np
from prepare import W

P = Path("data/processed")

if __name__ == "__main__":
    X = np.load(P / "X.npy", mmap_mode="r")
   
    val_idx = np.load(P / "val_idx.npy")
    train_idx = np.load(P / "train_idx.npy")
   
    rows = train_idx + W - 1
    mu = X[rows].mean(axis = 0)
    sigma = X[rows].std(axis = 0)
   
    last = val_idx + W - 1
    z = (X[last] - mu) / sigma
    score = np.abs(z).max(axis=1)

    print("mu:", mu)
    print("sigma:", sigma)
    print("median score:", np.median(score), "max score:", score.max())
    np.save(P / "baseline_val_score.npy", score)