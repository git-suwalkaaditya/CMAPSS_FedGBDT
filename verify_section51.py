"""Checks of section 5.1 of the paper on FD001.

(1) Federated training with the centralized bin edges reproduces centralized training.
(2) This GBDT and scikit-learn's histogram GBDT give similar errors on the test set.

python verify_section51.py --data CMAPSSData
--setting all    centralized training on all 100 engines (as in the paper)
--setting year6  data available at the end of year 6
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import cmapss as C
from fl_server import GBDTParams, train_federated_gbdt


class _SkClf:
    """Lets a scikit-learn classifier return the fault probability from predict()."""

    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


def _params(a, objective):
    if objective == "binary":
        return GBDTParams(
            objective="binary",
            n_trees=a.clf_trees,
            max_depth=a.clf_depth,
            learning_rate=a.lr,
            n_bins=a.n_bins,
        )
    return GBDTParams(
        objective="reg", n_trees=a.reg_trees, max_depth=a.reg_depth, learning_rate=a.lr, n_bins=a.n_bins
    )


def own(parts, p, edges=None):
    return train_federated_gbdt([q for q in parts if len(q[1])], p, edges=edges)


def sklearn(parts, p):
    X = np.vstack([q[0] for q in parts if len(q[1])])
    y = np.concatenate([q[1] for q in parts if len(q[1])])
    kw = dict(
        max_iter=p.n_trees,
        learning_rate=p.learning_rate,
        max_depth=p.max_depth,
        l2_regularization=p.reg_lambda,
        max_bins=p.n_bins,
        min_samples_leaf=1,
        early_stopping=False,
    )
    if p.objective == "binary":
        return _SkClf(HistGradientBoostingClassifier(**kw).fit(X, y))
    return HistGradientBoostingRegressor(**kw).fit(X, y)


def pipeline(snaps, feats, a, fit):
    clf = fit([C.clf_dataset(s, feats, a.n_healthy, a.n_faulty) for s in snaps], _params(a, "binary"))
    reg = fit([C.reg_dataset(s, feats, a.rul_cap) for s in snaps], _params(a, "reg"))
    return clf, reg


def test_scores(test_df, rul, feats, model, a):
    clf, reg = model
    preds, trues = [], []
    for u, g in test_df.groupby("engine_id"):
        g = g.sort_values("cycle")
        fc = C.detect_fault(clf, g, feats, a.consec)
        preds.append(
            float(np.clip(reg.predict(g.iloc[[-1]][feats].values)[0], 0, a.rul_cap))
            if fc is not None
            else a.rul_cap
        )
        trues.append(min(rul[u], a.rul_cap))
    return C.rmse(preds, trues), C.s1_score(preds, trues)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default="CMAPSSData")
    ap.add_argument("--setting", choices=["all", "year6"], default="all")
    ap.add_argument("--n-healthy", type=int, default=20)
    ap.add_argument("--n-faulty", type=int, default=50)
    ap.add_argument("--clf-trees", type=int, default=100)
    ap.add_argument("--clf-depth", type=int, default=5)
    ap.add_argument("--reg-trees", type=int, default=100)
    ap.add_argument("--reg-depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--n-bins", type=int, default=32)
    ap.add_argument("--consec", type=int, default=1)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--rul-cap", type=float, default=125)
    a = ap.parse_args()

    df = C.load_fd(os.path.join(a.data, "train_FD001.txt"))
    parts = C.assign_clients(df["engine_id"].unique(), C.DEFAULT_SIZES, None)
    sensors = C.sensor_selection([df[df["engine_id"].isin(parts["OEM"])]])
    df, feats = C.add_features(df, sensors, a.window)
    test_df, _ = C.add_features(C.load_fd(os.path.join(a.data, "test_FD001.txt")), sensors, a.window)
    rul = {
        i + 1: float(v)
        for i, v in enumerate(np.atleast_1d(np.loadtxt(os.path.join(a.data, "RUL_FD001.txt"))))
    }

    cut = 300 if a.setting == "year6" else 10**9
    snaps = [C.snapshot(df[df["engine_id"].isin(v)], cut, historical=(k == "OEM")) for k, v in parts.items()]
    pooled = [pd.concat(snaps)]
    label = "all 100 training engines" if a.setting == "all" else "year-6 snapshots, table-1 assignment"

    central = pipeline(pooled, feats, a, own)
    shared = lambda q, p: own(q, p, edges=(central[0] if p.objective == "binary" else central[1]).edges)
    fed = pipeline(snaps, feats, a, shared)
    X = test_df[feats].values
    print(
        f"[{label}] lossless on FD001, max|centralized - federated|: "
        f"classifier {np.abs(central[0].predict(X) - fed[0].predict(X)).max():.1e}, "
        f"regressor {np.abs(central[1].predict(X) - fed[1].predict(X)).max():.1e}"
    )
    for name, model in [
        ("this repo's GBDT", central),
        ("scikit-learn HistGB", pipeline(pooled, feats, a, sklearn)),
    ]:
        r, s = test_scores(test_df, rul, feats, model, a)
        print(f"[{label}] {name:20s} test RMSE {r:.2f}   score S {s:.0f}")


if __name__ == "__main__":
    main()
