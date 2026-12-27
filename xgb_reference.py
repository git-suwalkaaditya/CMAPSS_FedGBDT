"""Optional check: the centralized two-stage pipeline with the xgboost library, scored on the
FD001 test set. Compare with the output of verify_section51.py.

  pip install xgboost
  python xgb_reference.py --data CMAPSSData
"""

import argparse
import os
import numpy as np

import cmapss as C

try:
    import xgboost as xgb
except ImportError:
    raise SystemExit("xgboost not installed: pip install xgboost")


class _Clf:
    """Lets an XGBoost classifier return the fault probability from predict()."""

    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CMAPSSData")
    ap.add_argument("--n-healthy", type=int, default=20)
    ap.add_argument("--n-faulty", type=int, default=50)
    ap.add_argument("--consec", type=int, default=1)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--rul-cap", type=float, default=125)
    a = ap.parse_args()

    df = C.load_fd(os.path.join(a.data, "train_FD001.txt"))
    sensors = C.sensor_selection([df])
    df, feats = C.add_features(df, sensors, a.window)
    test, _ = C.add_features(C.load_fd(os.path.join(a.data, "test_FD001.txt")), sensors, a.window)
    rul = {i + 1: float(v) for i, v in enumerate(np.loadtxt(os.path.join(a.data, "RUL_FD001.txt")))}

    df = C.snapshot(df, 10**9, historical=True)
    X, y = C.clf_dataset(df, feats, a.n_healthy, a.n_faulty)
    clf = xgb.XGBClassifier(max_depth=5, learning_rate=0.1, n_estimators=100, eval_metric="logloss")
    clf.fit(X, y)
    clf = _Clf(clf)
    Xr, yr = C.reg_dataset(df, feats, a.rul_cap)
    reg = xgb.XGBRegressor(max_depth=4, learning_rate=0.1, n_estimators=100)
    reg.fit(Xr, yr)

    preds, trues = [], []
    for u, g in test.groupby("engine_id"):
        g = g.sort_values("cycle")
        fc = C.detect_fault(clf, g, feats, a.consec)
        p = (
            float(np.clip(reg.predict(g.iloc[[-1]][feats].values)[0], 0, a.rul_cap))
            if fc is not None
            else a.rul_cap
        )
        preds.append(p)
        trues.append(min(rul[u], a.rul_cap))
    print(
        f"XGBoost centralized (all 100 train engines) on FD001 test: "
        f"S1 = {C.s1_score(preds, trues):.1f}   RMSE = {C.rmse(preds, trues):.2f}"
    )


if __name__ == "__main__":
    main()
