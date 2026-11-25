# Score validation windows with the trained autoencoder and evaluate them event-wise.
from pathlib import Path
import numpy as np
import torch
from prepare import W
from autoencoder import AE, get_windows
from evaluate import make_alarm, evaluate
from explore_phase1 import load_labels
import torch.nn.functional as F

P = Path("data/processed")

if __name__ == "__main__":
    ckpt = torch.load(P / "ae.pt", weights_only=False)
    model = AE()
    model.load_state_dict(ckpt["model"])     
    model.eval()

    X = np.load(P / "X.npy")

    Z = ((X - ckpt["mu"]) / ckpt["sigma"]).astype(np.float32)
    del X
    val_idx = np.load(P / "val_idx.npy")
    anom = np.load(P / "anom.npy")
    all_ev = np.load(P / "all_ev.npy")

    score = np.empty(len(val_idx), dtype=np.float32)
    BATCH = 4096
    with torch.no_grad():
        for i in range(0, len(val_idx), BATCH):
            xb = torch.from_numpy(get_windows(Z, val_idx[i : i + BATCH]))
            rec = model.forward(xb)

            err = F.mse_loss(rec, xb, reduction="none")
            score[i:i + BATCH] = err.mean(dim=1).numpy()

    np.save(P / "ae_val_score.npy", score)
    print("median score:", np.median(score), "max score:", score.max())

    for thr in [0.3, 0.38, 0.5, 0.75, 1.0, 1.5, 2, 3, 5, 10, 20]:
        alarm = make_alarm(score, val_idx, thr, W, len(anom))
        r = evaluate(alarm, val_idx, W, anom, all_ev)

        print(f"thr={thr:<5} detected {r['detected']}/{r['events']}  "
              f"FA={r['false_alarms']:>5}  P={r['precision']:.2f} R={r['recall']:.2f} "
              f"F0.5={r['f05']:.2f}  delay={r['median_delay_min']} min")

    base = np.load(P / "baseline_val_score.npy")
    sorted_b, sorted_a = np.sort(base), np.sort(score)

    def per_row(s):
        row = np.full(len(anom), np.nan, dtype=np.float32)
        row[val_idx + W - 1] = s            
        return row

    base_row, ae_row = per_row(base), per_row(score)
    times = np.load(P / "times.npy")
    labels = load_labels(Path("../ESA-Mission1"))
    an = labels[labels["Category"] == "Anomaly"]
    step = np.timedelta64(30, "s")

    r = evaluate(make_alarm(score, val_idx, 0.5, W, len(anom)), val_idx, W, anom, all_ev)
    print("\nevent                          baseline max (rank)     AE max (rank)")
    for s, e, _ in r["details"]:
        t0, t1 = times[s], times[e - 1]
        ids = an[(an["StartTime"] < t1 + step) & (an["EndTime"] >= t0)]["ID"].unique()
        b, a = np.nanmax(base_row[s:e]), np.nanmax(ae_row[s:e])
        rb = np.searchsorted(sorted_b, b) / len(sorted_b)
        ra = np.searchsorted(sorted_a, a) / len(sorted_a)
        print(f"{str(t0)[:16]}  {','.join(ids):<10}  {b:7.1f} ({rb:.5f})   {a:9.3f} ({ra:.5f})")