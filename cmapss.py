"""C-MAPSS FD001: loading, assignment of engines to participants, yearly snapshots,
labels for the two stages, fault detection and error metrics.
"""

import numpy as np
import pandas as pd

OPS = ["op1", "op2", "op3"]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLS = ["engine_id", "cycle"] + OPS + SENSORS

# Number of engines per participant
DEFAULT_SIZES = {"OEM": 15, "Air1": 30, "Air2": 20, "Air3": 20, "Air4": 15}


def load_fd(path):
    """Read a C-MAPSS file (.txt from NASA, or .csv). Adds `life`, the last cycle of each engine."""
    if str(path).lower().endswith(".csv"):
        df = pd.read_csv(path).dropna(axis=1, how="all").iloc[:, :26]
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, :26]
    df.columns = COLS
    df["life"] = df.groupby("engine_id")["cycle"].transform("max")
    return df


def assign_clients(engine_ids, sizes=DEFAULT_SIZES, seed=None):
    """Split the engines among the participants: contiguous blocks (OEM = engines 1-15, ...)
    if seed is None, otherwise a random assignment with the same group sizes."""
    ids = sorted(engine_ids)
    if seed is not None:
        ids = list(np.random.default_rng(seed).permutation(ids))
    out, i = {}, 0
    for name, n in sizes.items():
        out[name] = [int(u) for u in ids[i : i + n]]
        i += n
    return out


def sensor_selection(frames, std_tol=0.01):
    """Names of the sensors that are not constant. Pass the OEM's data only, so that no
    airline data is used outside the accounted DP releases."""
    n = sum(len(f) for f in frames)
    s = sum(f[SENSORS].sum().values for f in frames)
    ss = sum((f[SENSORS] ** 2).sum().values for f in frames)
    std = np.sqrt(np.maximum(ss / n - (s / n) ** 2, 0))
    return [c for c, sd in zip(SENSORS, std) if sd > std_tol]


def add_features(df, sensors, window=5):
    """Add a causal rolling mean of every sensor (uses past cycles of the same engine only)."""
    df = df.sort_values(["engine_id", "cycle"]).copy()
    feats = list(sensors)
    if window and window > 1:
        roll = (
            df.groupby("engine_id")[sensors]
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        for c in sensors:
            df[f"{c}_rm{window}"] = roll[c]
            feats.append(f"{c}_rm{window}")
    return df, feats


def snapshot(df_part, cutoff, historical):
    """Data that a participant holds at a cycle cutoff (historical=True: complete histories).

    Adds `failed` (engine has failed by the cutoff) and `observed` (cycles seen so far), and
    blanks `life` for running engines so that no future failure time can reach the training."""
    snap = (df_part if historical else df_part[df_part["cycle"] <= cutoff]).copy()
    snap["failed"] = True if historical else snap["life"] <= cutoff
    snap["observed"] = snap["life"] if historical else snap["life"].clip(upper=cutoff)
    snap["life"] = snap["life"].where(snap["failed"])
    return snap


# Privacy condition: both training sets select a record by its own cycle number and by engine
# metadata only, never by row position, other records or a model output. One record therefore
# changes at most one row of each set, which is the sensitivity assumed in dp.py.


def clf_dataset(snap, feats, n_healthy=20, n_faulty=50):
    """Stage 1 labels: the first n_healthy cycles are healthy (0), the last n_faulty cycles of
    failed engines are faulty (1). Running engines contribute healthy rows only."""
    c = snap["cycle"].values
    healthy = (snap["observed"].values >= n_healthy) & (c <= n_healthy)
    life = snap["life"].fillna(-1).values
    faulty = snap["failed"].values & (life >= n_healthy + n_faulty) & (c > life - n_faulty)
    X = snap[feats].values
    return np.vstack([X[healthy], X[faulty]]), np.concatenate(
        [np.zeros(healthy.sum()), np.ones(faulty.sum())]
    )


def reg_dataset(snap, feats, rul_cap=125, max_rows_per_engine=None):
    """Stage 2 targets: all cycles of failed engines, with target min(RUL, rul_cap).
    max_rows_per_engine thins out each engine to a bounded number of rows (engine-level DP)."""
    f = snap[snap["failed"].astype(bool)]
    if max_rows_per_engine and len(f):
        step = np.ceil(f["life"] / max_rows_per_engine)
        f = f[(f["life"] - f["cycle"]) % step == 0]
    y = np.minimum((f["life"] - f["cycle"]).values.astype(float), rul_cap)
    return f[feats].values, y


def detect_fault(clf, g, feats, consec=1, thr=0.5):
    """First cycle at which `consec` consecutive cycles are classified as faulty, or None.
    Used at prediction time only."""
    flags = clf.predict(g[feats].values) >= thr
    run, cyc = 0, g["cycle"].values
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= consec:
            return int(cyc[i])
    return None


def s1_score(pred, true, a_early=13.0, a_late=10.0):
    """PHM08 score. With d = pred - true, late predictions (d > 0) are penalised harder."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    early, late = d[d < 0], d[d >= 0]
    return float(np.sum(np.exp(-early / a_early) - 1) + np.sum(np.exp(late / a_late) - 1))


def rmse(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.sqrt(np.mean((pred - true) ** 2))) if len(true) else float("nan")
