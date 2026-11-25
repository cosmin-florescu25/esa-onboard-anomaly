import numpy as np

MIN_PER_ROW = 0.5  # 30 s grid -> 0.5 minutes per row


def runs(mask):
    # Start and end (exclusive) row of each contiguous run of True values.
    m = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(m)
    return np.where(d == 1)[0], np.where(d == -1)[0]

def make_alarm(score, idx, thr, W, n_rows):
    # Per-row alarm mask: True at the last row of every window whose score > thr.
    alarm = np.zeros(n_rows, dtype=bool)
    alarm[idx[score > thr] + W - 1] = True
    return alarm


def evaluate(alarm, idx, W, anom, all_ev):
    # Event-wise metrics over the rows covered by the windows in idx.
    covered = np.zeros(len(anom), dtype=bool)
    covered[idx + W - 1] = True

    # Anomaly events = contiguous runs of anomalous rows inside the evaluated period
    starts, ends = runs(anom)
    keep = np.array([covered[s:e].any() for s, e in zip(starts, ends)], dtype=bool)
    starts, ends = starts[keep], ends[keep]

    # Detection and delay per event
    detected, delays, details = 0, [], []
    for s, e in zip(starts, ends):
        hit = alarm[s:e]
        details.append((s, e, bool(hit.any())))
        if hit.any():
            detected += 1
            delays.append(np.argmax(hit) * MIN_PER_ROW)

    # False alarm episodes: alarm runs in the evaluated period that touch NO labelled event.
    # An alarm that starts inside an event and lasts beyond it is one detection, not a false alarm.
    a_starts, a_ends = runs(alarm & covered)
    n_fa = int(sum(not all_ev[s:e].any() for s, e in zip(a_starts, a_ends)))
    days = covered.sum() * MIN_PER_ROW / 60 / 24

    n_ev = len(starts)
    P = detected / (detected + n_fa) if detected + n_fa else 0.0
    R = detected / n_ev if n_ev else 0.0
    F = 1.25 * P * R / (0.25 * P + R) if P + R else 0.0
    return dict(events=n_ev, detected=detected, false_alarms=n_fa,
                fa_per_day=n_fa / days, precision=P, recall=R, f05=F,
                median_delay_min=float(np.median(delays)) if delays else None,
                details=details)