from pathlib import Path
import pandas as pd
from explore_phase1 import CHANNELS
import numpy as np
from explore_phase1 import load_labels

W = 192
STEP = 32

def load_all() -> pd.DataFrame:
    lst = []
    for ch in CHANNELS:
        lst.append(pd.read_pickle(Path(f"data/cache/{ch}.pkl")))
    pdt = pd.concat(lst, axis = 1)
    pdt = pdt.astype("float32")
    return pdt

def regularize(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("30s").mean()

def segment_ids(df: pd.DataFrame) -> np.ndarray:
    "it calculates segments delimitated by NA"
    mask = df.isna().any(axis = 1)
    prev = mask.shift(1, fill_value=True)
    start = ~mask & prev
    seg = start.cumsum()
    return np.where(mask, -1, seg)

def event_mask(index: pd.DatetimeIndex, labels: pd.DataFrame, categories: list) -> np.ndarray:
    unknown = set(categories) - set(labels["Category"].unique())
    assert not unknown, f"Unknown categories: {unknown}"
    mask = np.zeros(len(index), dtype=bool)

    filtered_labels = labels[labels["Category"].isin(categories)]

    for _, r in filtered_labels.iterrows():
        start = index.searchsorted(r["StartTime"].floor("30s"))
        end = index.searchsorted(r["EndTime"], side="right")
        mask[start:end] = True

    return mask

def valid_starts(seg: np.ndarray, W: int) -> np.ndarray:
    # checks if each window is valid. For a window to be valid it doesn't have NaN (-1)
    mask = np.zeros(0, dtype=bool)
    if len(seg) < W:
        return mask
    first = seg[: len(seg) - W + 1]
    last = seg[W - 1 :]
    mask = (first != -1) & (first == last)
    return mask

def touches(mask: np.ndarray, W: int) -> np.ndarray:
    # checks if each window is affected by an event, it only needs one positive
    win = np.lib.stride_tricks.sliding_window_view(mask, W)
    return win.any(axis=1)
    
if __name__ == "__main__":
    df = regularize(load_all())
    seg = segment_ids(df)
    labels = load_labels(Path("../ESA-Mission1"))
    all_ev = event_mask(df.index, labels, ["Anomaly", "Rare Event", "Communication Gap"])
    anom = event_mask(df.index, labels, ["Anomaly"])

    valid = valid_starts(seg, W)
    ev = touches(all_ev, W)

    # each year represents the year of a window, a small tradeoff would be in the new year's eve
    years = df.index[W - 1:].year.to_numpy()

    # train set <= 2008, where each window is valid (doesn't have NaN) and
    # doesn't contain an event
    # appropiate windows are simmmilar so we use a STEP
    train_idx = np.where(valid & ~ev & (years <= 2008))[0][::STEP]

    val_idx = np.where((valid) & (years >= 2009) & (years <= 2010))[0]

    test_idx = np.where(valid & (years >= 2011))[0]
    print("time in any event:", all_ev.mean(), "| in anomalies:", anom.mean())
    print("train:", len(train_idx), "val:", len(val_idx), "test:", len(test_idx))
    print("train years:", years[train_idx].min(), "-", years[train_idx].max())
    print("val years:  ", years[val_idx].min(), "-", years[val_idx].max())
    print("test years: ", years[test_idx].min(), "-", years[test_idx].max())
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", df.to_numpy(dtype="float32"))   
    np.save(out / "anom.npy", anom)
    np.save(out / "all_ev.npy", all_ev)
    np.save(out / "train_idx.npy", train_idx)
    np.save(out / "val_idx.npy", val_idx)
    np.save(out / "test_idx.npy", test_idx)
    np.save(out / "times.npy", df.index.to_numpy())