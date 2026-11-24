from pathlib import Path
import numpy as np
from prepare import W
from evaluate import make_alarm, evaluate
from explore_phase1 import load_labels

P = Path("data/processed")

if __name__ == "__main__":
    X = np.load(P / "X.npy", mmap_mode="r")
   
    val_idx = np.load(P / "val_idx.npy")
    train_idx = np.load(P / "train_idx.npy")
    anom = np.load(P / "anom.npy")
    all_ev = np.load(P / "all_ev.npy")
    rows = train_idx + W - 1
    mu = X[rows].mean(axis = 0)
    sigma = X[rows].std(axis = 0)
   
    last = val_idx + W - 1
    z = (X[last] - mu) / sigma
    score = np.abs(z).max(axis=1)

    np.save(P / "baseline_val_score.npy", score)

    print("mu:", mu)
    print("sigma:", sigma)
    print("median score:", np.median(score), "max score:", score.max())


    for thr in [3, 4, 5, 6, 8, 10, 15, 20]:
        alarm = make_alarm(score, val_idx, thr, W, len(anom))
        r = evaluate(alarm, val_idx, W, anom, all_ev)
        print(f"thr={thr:>3}  detected {r['detected']}/{r['events']}  "
              f"FA={r['false_alarms']:>5} ({r['fa_per_day']:.1f}/day)  "
              f"P={r['precision']:.2f} R={r['recall']:.2f} F0.5={r['f05']:.2f}  "
              f"delay={r['median_delay_min']} min")

    THR = 8
    score_row = np.full(len(anom), np.nan, dtype=np.float32)
    score_row[val_idx + W - 1] = score

    times = np.load(P / "times.npy")
    labels = load_labels(Path("../ESA-Mission1"))
    an = labels[labels["Category"] == "Anomaly"]
    step = np.timedelta64(30, "s")


    r = evaluate(make_alarm(score, val_idx, THR, W, len(anom)), val_idx, W, anom, all_ev)
    for s, e, hit in r["details"]:
        t0, t1 = times[s], times[e - 1]
        ids = an[(an["StartTime"] < t1 + step) & (an["EndTime"] >= t0)].drop_duplicates("ID")
        print(t0, "->", t1, "DETECTED" if hit else "MISSED  ",
              f"max score {np.nanmax(score_row[s:e]):6.1f}",
              ids[["ID", "Locality", "Length"]].values.tolist())
