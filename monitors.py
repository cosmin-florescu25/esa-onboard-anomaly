# FDIR layer: N-of-M persistence on the limit check + orbit-to-orbit level-change monitor.
from pathlib import Path
import numpy as np
from prepare import W
from evaluate import make_alarm, evaluate

P = Path("data/processed")


def persistence(alarm, N, M):
    # Raise an alarm only if at least N of the last M rows had a raw alarm
    c = np.concatenate(([0], np.cumsum(alarm, dtype=np.int64)))
    out = np.zeros_like(alarm)
    out[M - 1:] = (c[M:] - c[:-M]) >= N      # number of raw alarms in rows [t-M+1, t]
    return out


def window_means(Z, starts, W):
    # Mean of every channel over the window [start, start+W), for all starts at once.
    C = np.concatenate([np.zeros((1, Z.shape[1])),
                        np.cumsum(np.nan_to_num(Z), axis=0, dtype=np.float64)])
    return (C[starts + W] - C[starts]) / W


def window_has_nan(Z, starts, W):
    # True if the window [start, start+W) contains at least one gap row.
    n = np.concatenate(([0], np.cumsum(np.isnan(Z).any(axis=1), dtype=np.int64)))
    return (n[starts + W] - n[starts]) > 0


def step_score(Z, idx, W):
    # Largest |change of the mean level| between the current orbit and the previous one.
    prev = np.clip(idx - W, 0, None)
    ok = (idx - W >= 0) & ~window_has_nan(Z, prev, W)     # previous orbit must be complete
    d = window_means(Z, idx, W) - window_means(Z, prev, W)
    s = np.abs(d).max(axis=1)
    s[~ok] = 0.0
    return s.astype(np.float32)


def show(name, r):
    print(f"{name:<28} detected {r['detected']}/{r['events']}  FA={r['false_alarms']:>5}  "
          f"P={r['precision']:.2f} R={r['recall']:.2f} F0.5={r['f05']:.2f}  "
          f"delay={r['median_delay_min']} min")


if __name__ == "__main__":
    X = np.load(P / "X.npy")
    train_idx = np.load(P / "train_idx.npy")
    val_idx = np.load(P / "val_idx.npy")
    anom = np.load(P / "anom.npy")
    all_ev = np.load(P / "all_ev.npy")

    rows = train_idx + W - 1
    mu, sigma = X[rows].mean(axis=0), X[rows].std(axis=0)
    Z = ((X - mu) / sigma).astype(np.float32)
    del X
    base = np.load(P / "baseline_val_score.npy")

    # 1) Limit check + N-of-M persistence
    print("Limit check + N-of-M persistence: ")
    for thr in [3, 3.5, 4]:
        raw = make_alarm(base, val_idx, thr, W, len(anom))
        for N, M in [(1, 1), (3, 4), (5, 6), (10, 12), (20, 24)]:
            alarm = persistence(raw, N, M)
            r = evaluate(alarm, val_idx, W, anom, all_ev)
            show(f"thr={thr} N={N}/M={M}", r)

    # 2) Orbit-to-orbit level-change monitor
    step = step_score(Z, val_idx, W)
    np.save(P / "step_val_score.npy", step)
    print("\nLevel-change monitor:")
    print("step score: median", np.median(step), " 99.9%:", np.quantile(step, 0.999), " max:", step.max())
    for thr in [0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]:
        alarm = make_alarm(step, val_idx, thr, W, len(anom))
        r = evaluate(alarm, val_idx, W, anom, all_ev)
        show(f"step thr={thr}", r)

    # 3) Two-tier monitor: fast limit check (thr 8) OR slow level-change monitor
    print("\nTwo-tier: limit check (8) OR level-change: ")
    fast = make_alarm(base, val_idx, 8, W, len(anom))
    for thr in [0.2, 0.3, 0.4, 0.5, 0.75]:
        slow = make_alarm(step, val_idx, thr, W, len(anom))
        alarm = fast | slow 
        r = evaluate(alarm, val_idx, W, anom, all_ev)
        show(f"fast OR step thr={thr}", r)

    print("\nTwo-tier: instant limit check (8) OR persistent low-threshold check ")
    for thr in [3, 3.5]:
        raw = make_alarm(base, val_idx, thr, W, len(anom))
        for N, M in [(5, 6), (10, 12), (20, 24)]:
            alarm = fast | persistence(raw, N, M)
            r = evaluate(alarm, val_idx, W, anom, all_ev)
            show(f"fast OR thr={thr} N={N}/M={M}", r)

    raw = make_alarm(base, val_idx, 3, W, len(anom))
    r = evaluate(fast | persistence(raw, 10, 12), val_idx, W, anom, all_ev)
    times = np.load(P / "times.npy")
    for s, e, hit in r["details"]:
        print(str(times[s])[:16], "DETECTED" if hit else "MISSED")