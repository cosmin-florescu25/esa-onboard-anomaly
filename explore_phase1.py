"""
Faza 1 - Explorare ESA-ADB, Mission1, canalele 41-46 (subsystem_5).

Rulare:
    python explore_phase1.py --data ~/Desktop/Proiecte/ESA-Mission1

Produce:
    results/figures/overview.png      - cele 6 canale pe toata misiunea, cu anomaliile marcate
    results/figures/zoom_event.png    - zoom pe un eveniment de tip "Anomaly"
    results/stats.txt                 - statistici: esantionare, goluri, evenimente
    data/cache/channel_XX.pkl         - canalele decomprimate (incarcare rapida la fazele urmatoare)
"""
import argparse
import io
import pickle
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CHANNELS = [f"channel_{i}" for i in range(41, 47)]
CATEGORY_COLORS = {"Anomaly": "red", "Rare Event": "orange"}


def _to_naive_utc(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_convert(None) if idx.tz is not None else idx


def load_channel(data_dir: Path, name: str, cache_dir: Path) -> pd.Series:
    """Incarca un canal din channels/<name>.zip ca pd.Series cu DatetimeIndex (UTC naiv)."""
    cache = cache_dir / f"{name}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)

    with zipfile.ZipFile(data_dir / "channels" / f"{name}.zip") as z:
        member = z.namelist()[0]
        raw = z.read(member)

    # Fisierele din dataset sunt pickle-uri pandas; fallback pe CSV daca nu.
    # (pickle executa cod la incarcare: OK doar pentru date din sursa oficiala - Zenodo ESA)
    try:
        obj = pickle.loads(raw)
    except Exception:
        obj = pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True)

    s = obj.iloc[:, 0] if isinstance(obj, pd.DataFrame) else obj
    s = s.copy()
    s.index = _to_naive_utc(pd.DatetimeIndex(s.index))
    s = s.sort_index()
    s.name = name

    cache_dir.mkdir(parents=True, exist_ok=True)
    s.to_pickle(cache)
    return s


def load_labels(data_dir: Path) -> pd.DataFrame:
    """labels.csv + anomaly_types.csv, filtrate pe canalele noastre."""
    labels = pd.read_csv(data_dir / "labels.csv")
    types = pd.read_csv(data_dir / "anomaly_types.csv")
    labels = labels[labels["Channel"].isin(CHANNELS)].copy()
    for col in ("StartTime", "EndTime"):
        labels[col] = pd.to_datetime(labels[col], utc=True).dt.tz_convert(None)
    labels = labels.merge(types, on="ID", how="left")
    labels["Duration"] = labels["EndTime"] - labels["StartTime"]
    return labels


def describe(series: dict, labels: pd.DataFrame) -> str:
    lines = []
    for name, s in series.items():
        dt = s.index.to_series().diff().dropna()
        med = dt.median()
        gaps = (dt > 5 * med).sum()
        lines.append(
            f"{name}: {len(s):,} puncte | {s.index.min()} -> {s.index.max()} | "
            f"esantionare mediana {med} | goluri (>5x mediana): {gaps} | "
            f"NaN: {s.isna().sum()} | min {s.min():.3g} max {s.max():.3g}"
        )
    lines.append("")
    lines.append(f"Evenimente unice (ID) pe canalele 41-46: {labels['ID'].nunique()}")
    lines.append("Pe categorie (ID unice):")
    lines.append(labels.drop_duplicates("ID")["Category"].value_counts().to_string())
    lines.append("")
    lines.append("Randuri de etichete pe canal:")
    lines.append(labels["Channel"].value_counts().sort_index().to_string())
    lines.append("")
    lines.append("Durata evenimentelor:")
    lines.append(labels.drop_duplicates("ID")["Duration"].describe().to_string())
    for col in ("Dimensionality", "Locality", "Length"):
        if col in labels:
            lines.append("")
            lines.append(f"{col}:")
            lines.append(labels.drop_duplicates("ID")[col].value_counts().to_string())
    return "\n".join(lines)


def shade_events(ax, labels: pd.DataFrame, channel: str, t0=None, t1=None):
    ev = labels[labels["Channel"] == channel]
    if t0 is not None:
        ev = ev[(ev["EndTime"] >= t0) & (ev["StartTime"] <= t1)]
    for _, r in ev.iterrows():
        ax.axvspan(r["StartTime"], r["EndTime"],
                   color=CATEGORY_COLORS.get(r["Category"], "gray"), alpha=0.3, lw=0)


def plot_overview(series: dict, labels: pd.DataFrame, out: Path, rule: str = "1h"):
    fig, axes = plt.subplots(len(series), 1, figsize=(16, 2.2 * len(series)), sharex=True)
    for ax, (name, s) in zip(axes, series.items()):
        r = s.resample(rule).mean()
        ax.plot(r.index, r.values, lw=0.4, color="steelblue")
        shade_events(ax, labels, name)
        ax.set_ylabel(name, rotation=0, ha="right", fontsize=9)
    axes[0].set_title(f"Mission1, canalele 41-46 (medie pe {rule}); "
                      "rosu = Anomaly, portocaliu = Rare Event")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_zoom(series: dict, labels: pd.DataFrame, out: Path, margin="2D"):
    anomalies = labels[labels["Category"] == "Anomaly"].sort_values("StartTime")
    if anomalies.empty:
        print("Nicio anomalie de tip 'Anomaly' pe aceste canale - sar peste zoom.")
        return
    ev = anomalies.iloc[len(anomalies) // 2]  # un eveniment de la mijlocul misiunii
    t0 = ev["StartTime"] - pd.Timedelta(margin)
    t1 = ev["EndTime"] + pd.Timedelta(margin)

    fig, axes = plt.subplots(len(series), 1, figsize=(14, 2 * len(series)), sharex=True)
    for ax, (name, s) in zip(axes, series.items()):
        w = s.loc[t0:t1]
        ax.plot(w.index, w.values, lw=0.7, color="steelblue")
        shade_events(ax, labels, name, t0, t1)
        ax.set_ylabel(name, rotation=0, ha="right", fontsize=9)
    axes[0].set_title(f"Zoom pe {ev['ID']} ({ev['Category']}, {ev.get('Class', '')}), "
                      f"durata {ev['Duration']}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path, help="folderul ESA-Mission1")
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--cache", default=Path("data/cache"), type=Path)
    args = p.parse_args()
    data_dir = args.data.expanduser()
    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    series = {}
    for ch in CHANNELS:
        print(f"Incarc {ch}...", flush=True)
        series[ch] = load_channel(data_dir, ch, args.cache)
    labels = load_labels(data_dir)

    stats = describe(series, labels)
    print("\n" + stats)
    (args.out / "stats.txt").write_text(stats)

    plot_overview(series, labels, fig_dir / "overview.png")
    plot_zoom(series, labels, fig_dir / "zoom_event.png")
    print(f"\nGata. Figuri in {fig_dir}/, statistici in {args.out}/stats.txt")


if __name__ == "__main__":
    main()