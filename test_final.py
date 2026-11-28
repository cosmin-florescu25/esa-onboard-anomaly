#Final evaluation on the held-out test period (2011-2013).
# All thresholds were fixed on validation; this script is run once and nothing is tuned afterwards.
from pathlib import Path
import numpy as np
import torch
from prepare import W
from evaluate import make_alarm, evaluate
from autoencoder import AE, get_windows
from monitors import persistence
from explore_phase1 import load_labels

P = Path("data/processed")


def show(name, r):
    print(f"{name:<44} detected {r['detected']}/{r['events']}  "
          f"FA={r['false_alarms']:>4} ({r['fa_per_day']:.2f}/day)  "
          f"P={r['precision']:.2f} R={r['recall']:.2f} F0.5={r['f05']:.2f}  "
          f"delay={r['median_delay_min']} min")


if __name__ == "__main__":
    X = np.load(P / "X.npy")
    train_idx = np.load(P / "train_idx.npy")
    test_idx = np.load(P / "test_idx.npy")
    anom = np.load(P / "anom.npy")
    all_ev = np.load(P / "all_ev.npy")
    n = len(anom)

    # Same nominal statistics as every other method (last row of each clean training window)
    rows = train_idx + W - 1
    mu, sigma = X[rows].mean(axis=0), X[rows].std(axis=0)
    Z = ((X - mu) / sigma).astype(np.float32)
    del X

    # Limit-check score: largest |z| across channels at the decision row
    base = np.abs(Z[test_idx + W - 1]).max(axis=1)

    # Autoencoder score: mean squared reconstruction error of each window
    ckpt = torch.load(P / "ae.pt", weights_only=False)
    assert np.allclose(ckpt["mu"], mu) and np.allclose(ckpt["sigma"], sigma), "normalisation mismatch"
    model = AE()
    model.load_state_dict(ckpt["model"])
    model.eval()
    ae = np.empty(len(test_idx), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(test_idx), 4096):
            xb = torch.from_numpy(get_windows(Z, test_idx[i:i + 4096]))
            ae[i:i + 4096] = ((model(xb) - xb) ** 2).mean(dim=1).numpy()

    # Detectors with the thresholds chosen on validation
    fast = make_alarm(base, test_idx, 8, W, n)
    raw3 = make_alarm(base, test_idx, 3, W, n)
    detectors = {
        "Limit check (thr 8)": fast,
        "Two-tier: thr 8 instant OR thr 3 persistent 10/12": fast | persistence(raw3, 10, 12),
        "Autoencoder (thr 3)": make_alarm(ae, test_idx, 3, W, n),
        "Autoencoder (thr 0.5)": make_alarm(ae, test_idx, 0.5, W, n),
    }

    print("TEST 2011-2013: ")
    results = {}
    for name, alarm in detectors.items():
        results[name] = evaluate(alarm, test_idx, W, anom, all_ev)
        show(name, results[name])

    # Which events did each detector catch? (all detectors share the same event list)
    times = np.load(P / "times.npy")
    labels = load_labels(Path("../ESA-Mission1"))
    an = labels[labels["Category"] == "Anomaly"]
    step = np.timedelta64(30, "s")
    names = list(detectors)
    print("\nevent             ID(s)        " + "  ".join(f"D{k + 1}" for k in range(len(names))))
    for j, (s, e, _) in enumerate(results[names[0]]["details"]):
        t0, t1 = times[s], times[e - 1]
        ids = an[(an["StartTime"] < t1 + step) & (an["EndTime"] >= t0)]
        info = ",".join(f"{i}({l[0]})" for i, l in ids[["ID", "Locality"]].drop_duplicates("ID").values)
        marks = "  ".join(" x" if results[nm]["details"][j][2] else " ." for nm in names)
        print(f"{str(t0)[:16]}  {info:<12} {marks}")
    print("\n" + "\n".join(f"D{k + 1} = {nm}" for k, nm in enumerate(names)))