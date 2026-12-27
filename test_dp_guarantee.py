"""Tests the three facts on which the privacy guarantee rests, on FD001.

(1) Removing any one record changes at most one row of each training set.
(2) The leaf sums of a tree then change by at most C_g (gradients) and C_h (hessians).
(3) The noise left after a participant removes its own share has a std of at least sigma.

python test_dp_guarantee.py --data CMAPSSData
"""

import argparse
import os

import numpy as np

import cmapss as C
from dp import eps_from_rho, noise_multiplier, rho_from_eps
from fl_client import FLClient
from fl_server import GBDTParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CMAPSSData")
    ap.add_argument("--cutoff", type=int, default=300)
    a = ap.parse_args()
    df = C.load_fd(os.path.join(a.data, "train_FD001.txt"))
    sensors = C.sensor_selection([df[df["engine_id"] <= 15]])
    df, feats = C.add_features(df, sensors, 5)
    df["row"] = np.arange(len(df), dtype=float)  # record identifier

    # (1) every record is removed once
    worst_c = worst_r = tried = 0
    for u, g in df.groupby("engine_id"):
        snap = C.snapshot(g, a.cutoff, historical=u <= 15)
        c0 = set(C.clf_dataset(snap, ["row"], 20, 50)[0][:, 0])
        r0 = set(C.reg_dataset(snap, ["row"], 125)[0][:, 0])
        for r in snap["row"]:
            s1 = snap[snap["row"] != r]
            worst_c = max(worst_c, len(c0 ^ set(C.clf_dataset(s1, ["row"], 20, 50)[0][:, 0])))
            worst_r = max(worst_r, len(r0 ^ set(C.reg_dataset(s1, ["row"], 125)[0][:, 0])))
            tried += 1
    print(
        f"(1) {tried} single-record removals: largest change = {worst_c} classifier row, {worst_r} regressor row"
    )
    assert worst_c <= 1 and worst_r <= 1

    # (2) sensitivity of the released leaf sums
    rng = np.random.default_rng(0)
    snap = C.snapshot(df, a.cutoff, historical=False)
    for obj, (X, y), cg, ch in (
        ("binary", C.clf_dataset(snap, feats, 20, 50), 1.0, 0.25),
        ("reg", C.reg_dataset(snap, feats, 125), 1.0, 1.0),
    ):
        y = y / (125 if obj == "reg" else 1)
        p = GBDTParams(objective=obj, clip_g=cg, clip_h=ch, split_mode="random")
        edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, 33)[1:-1])) for j in range(X.shape[1])]

        def leaf_sums(keep):
            c = FLClient(X[keep], y[keep])
            c.setup(edges, 0.3, p, 5, 0)
            c.begin_tree()
            c.node = leaf[keep]
            return c.node_sums(list(range(32)))

        leaf = rng.integers(0, 32, len(y))  # any data-independent assignment
        full = leaf_sums(np.ones(len(y), bool))
        mg = mh = 0.0
        for i in rng.choice(len(y), 500, replace=False):
            k = np.ones(len(y), bool)
            k[i] = False
            G, H = leaf_sums(k)
            mg, mh = max(mg, np.linalg.norm(G - full[0])), max(mh, np.linalg.norm(H - full[1]))
        print(
            f"(2) {obj:6s}: largest change of leaf sums  G {mg:.3f} <= C_g = {cg},  H {mh:.3f} <= C_h = {ch}"
        )
        assert mg <= cg + 1e-9 and mh <= ch + 1e-9

    # (3) noise seen by a participant that subtracts its own share
    sigma, n = 7.0, 5
    p = GBDTParams(objective="reg", sigma_g=sigma, sigma_h=sigma, split_mode="random")
    shares = []
    for i in range(n):
        c = FLClient(np.empty((0, 1)), np.empty(0))
        c.setup([np.array([0.0])], 0.0, p, n, i)
        shares.append(c._noise(200_000, sigma))
    left = np.sum(shares[1:], axis=0).std()
    print(f"(3) noise std for the server after removing its own share: {left:.3f} (target sigma = {sigma})")
    assert left > 0.99 * sigma

    for eps in (10, 5, 1):
        rho = rho_from_eps(eps, 1e-5)
        print(
            f"    eps = {eps:>2}/year: rho = {rho:.4f}, kappa = {noise_multiplier(rho / 2, 100, 5, len(feats), 'random'):.1f}, "
            f"eps after 6 years = {eps_from_rho(6 * rho, 1e-5):.1f}"
        )
    print("OK")


if __name__ == "__main__":
    main()
