"""Six-year fleet experiment on C-MAPSS FD001.

At the end of every year T, all models are retrained on the data available up to cycle 50 T
and evaluated on the airline engines still in service and on the official test set.

Regimes
  Local        each airline trains alone and uses the OEM's model until its first failure
  OEM model    the model trained on the OEM's 15 engines, never replaced
  Centralized  raw data of all participants pooled
  Federated    exact histogram protocol, no noise
  Fed-DP(eps)  random-split trees with Gaussian noise, (eps, delta)-DP per year

Example
  python run_experiment.py --data CMAPSSData --repeats 6 --jobs 2 --dp-eps 1 5 10
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cmapss as C
from dp import rho_from_eps, eps_from_rho, noise_multiplier
from fl_server import GBDTParams, train_federated_gbdt

REGIME_ORDER = ["Local", "OEM model", "Centralized", "Federated"]


def make_params(a, objective, dp=None, seed=None):
    """Model settings from the command-line options; dp switches to the private mode."""
    if objective == "binary":
        base = dict(objective="binary", n_trees=a.clf_trees, max_depth=a.clf_depth)
    else:
        base = dict(objective="reg", n_trees=a.reg_trees, max_depth=a.reg_depth)
    p = GBDTParams(learning_rate=a.lr, n_bins=a.n_bins, seed=a.seed if seed is None else seed, **base)
    if dp is not None:
        p.split_mode = a.dp_split
        p.reg_lambda = a.dp_lambda
        if objective == "binary":
            p.clip_g, p.clip_h = 1.0, 0.25  # bounds that the logistic loss already satisfies
        else:
            p.y_scale, p.clip_g, p.clip_h = a.rul_cap, 1.0, 1.0
        p.sigma_g, p.sigma_h = dp["k"] * p.clip_g, dp["k"] * p.clip_h
    return p


def dp_noise(a, rho_model, objective, n_features):
    """Noise multiplier that spends the budget rho_model on one model."""
    trees = a.clf_trees if objective == "binary" else a.reg_trees
    depth = a.clf_depth if objective == "binary" else a.reg_depth
    unit = 1
    if a.dp_unit == "engine":
        unit = (a.n_healthy + a.n_faulty) if objective == "binary" else a.dp_rows_per_engine
    return dict(k=noise_multiplier(rho_model, trees, depth, n_features, a.dp_split, unit))


def train_pipeline(snaps, feats, a, dp_rho=None, public=None, seed=None):
    """Train the classifier and the regressor. Returns (clf, reg), or None with too little data.

    snaps   one snapshot per participant
    dp_rho  zCDP budget of this year, split equally between the two models
    public  bin edges and initial predictions from oem_public_values (private mode)
    seed    must differ for every private release, or the noise could be cancelled"""
    clf_parts = [C.clf_dataset(s, feats, a.n_healthy, a.n_faulty) for s in snaps]
    rows_cap = a.dp_rows_per_engine if (dp_rho and a.dp_unit == "engine") else None
    reg_parts = [C.reg_dataset(s, feats, a.rul_cap, rows_cap) for s in snaps]
    y_all = np.concatenate([y for _, y in clf_parts])
    if len(y_all) == 0 or y_all.min() == y_all.max() or sum(len(y) for _, y in reg_parts) < a.min_reg_rows:
        return None
    models = []
    for k, (objective, parts) in enumerate((("binary", clf_parts), ("reg", reg_parts))):
        noise = dp_noise(a, dp_rho / 2, objective, len(feats)) if dp_rho else None
        kw = (
            dict(
                edges=public["edges"], base_score=public["clf_base" if objective == "binary" else "reg_base"]
            )
            if dp_rho
            else {}
        )
        models.append(
            train_federated_gbdt(
                parts,
                make_params(a, objective, noise, None if seed is None else seed + k),
                feature_names=feats,
                **kw,
            )
        )
    return tuple(models)


def oem_public_values(oem_frame, feats, a):
    """Bin edges and initial predictions computed from the OEM's own data, so that no airline
    data is used outside the accounted releases."""
    qs = np.linspace(0, 1, a.n_bins + 1)[1:-1]
    X = oem_frame[feats].values
    edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
    clf_base = a.n_faulty / (a.n_healthy + a.n_faulty)
    reg_base = float(np.minimum(oem_frame["life"] - oem_frame["cycle"], a.rul_cap).mean())
    return dict(edges=edges, clf_base=clf_base, reg_base=reg_base)


def evaluate(df_eval, feats, models, cutoff, a):
    """Two-stage RUL prediction for every airline engine in service at the cutoff.
    models(u) returns the (clf, reg) pair used for engine u."""
    rows = []
    for u, g in df_eval.groupby("engine_id"):
        g = g.sort_values("cycle")
        life = int(g["life"].iloc[0])
        if life <= cutoff:
            continue
        obs, true, m = g[g["cycle"] <= cutoff], life - cutoff, models(u)
        if m is None:
            rows.append(dict(engine_id=u, true=true, has_model=False, flagged=False, pred=np.nan))
            continue
        clf, reg = m
        fc = C.detect_fault(clf, obs, feats, a.consec)
        pred = (
            float(np.clip(reg.predict(obs.iloc[[-1]][feats].values)[0], 0.0, a.rul_cap))
            if fc is not None
            else np.nan
        )
        rows.append(
            dict(engine_id=u, true=true, has_model=True, flagged=fc is not None, fault_cycle=fc, pred=pred)
        )
    return pd.DataFrame(rows)


def metrics(ev, a):
    """Scores of one regime. *_all covers every engine in service (an unflagged engine counts as
    RUL = cap); *_flagged covers flagged engines only and is not comparable between regimes."""
    out = dict(n_running=len(ev))
    if len(ev) == 0 or not ev["has_model"].any():
        return out
    ev = ev[ev["has_model"]]
    fl = ev[ev["flagged"]]
    out["n_flagged"] = int(len(fl))
    out["n_missed"] = int(((~ev["flagged"]) & (ev["true"] <= a.miss_horizon)).sum())
    out["S1_flagged"] = C.s1_score(fl["pred"], fl["true"]) if len(fl) else 0.0
    out["RMSE_flagged"] = C.rmse(fl["pred"], fl["true"])
    pred_all = np.where(ev["flagged"], np.clip(ev["pred"], 0, a.rul_cap), a.rul_cap)
    true_all = np.minimum(ev["true"], a.rul_cap)
    out["S1_all"] = C.s1_score(pred_all, true_all)
    out["RMSE_all"] = C.rmse(pred_all, true_all)
    return out


def eval_test_set(test_df, rul, feats, model, a):
    """Score S and RMSE on the 100 official test engines."""
    clf, reg = model
    preds, trues = [], []
    for u, g in test_df.groupby("engine_id"):
        g = g.sort_values("cycle")
        fc = C.detect_fault(clf, g, feats, a.consec)
        p = (
            float(np.clip(reg.predict(g.iloc[[-1]][feats].values)[0], 0, a.rul_cap))
            if fc is not None
            else a.rul_cap
        )
        preds.append(p)
        trues.append(min(rul[u], a.rul_cap))
    return C.s1_score(preds, trues), C.rmse(preds, trues)


def run_once(df_raw, a, rep, test=None):
    """All years and regimes for one assignment of engines to participants."""
    seed = None if (a.repeats == 1 and not a.shuffle) else a.seed + rep
    parts = C.assign_clients(df_raw["engine_id"].unique(), C.DEFAULT_SIZES, seed)
    owner = {u: k for k, us in parts.items() for u in us}
    customers = [k for k in parts if k != "OEM"]

    sensors = C.sensor_selection([df_raw[df_raw["engine_id"].isin(parts["OEM"])]])
    df, feats = C.add_features(df_raw, sensors, a.window)
    frames = {k: df[df["engine_id"].isin(v)] for k, v in parts.items()}
    eval_df = df[df["engine_id"].isin(sum((parts[k] for k in customers), []))]
    public = oem_public_values(frames["OEM"], feats, a)
    test_df = None
    if test is not None:
        test_df, _ = C.add_features(test[0], sensors, a.window)

    rows, details, comm = [], [], []
    for T in range(1, a.years + 1):
        cut = a.cycles_per_year * T
        snaps = {k: C.snapshot(frames[k], cut, historical=(k == "OEM")) for k in parts}

        models = {
            "Centralized": train_pipeline([pd.concat(snaps.values())], feats, a),
            "Federated": train_pipeline(list(snaps.values()), feats, a),
        }
        for i, eps in enumerate(a.dp_eps):
            dp_seed = a.seed + 1_000_000 * rep + 10_000 * T + 100 * i  # fresh noise per release
            models[f"Fed-DP(eps={eps:g})"] = train_pipeline(
                list(snaps.values()),
                feats,
                a,
                dp_rho=rho_from_eps(eps, a.dp_delta),
                public=public,
                seed=dp_seed,
            )
        local = {k: train_pipeline([snaps[k]], feats, a) for k in parts}
        local = {k: (m if m is not None else local["OEM"]) for k, m in local.items()}
        if models["Federated"] is not None:
            c1, c2 = models["Federated"][0].comm, models["Federated"][1].comm
            comm.append(
                dict(
                    repeat=rep,
                    year=T,
                    clf_floats_up=c1.floats_up,
                    reg_floats_up=c2.floats_up,
                    clf_rounds=c1.rounds,
                    reg_rounds=c2.rounds,
                )
            )

        getters = {"Local": lambda u: local[owner[u]], "OEM model": lambda u: local["OEM"]}
        getters.update({k: (lambda u, m=m: m) for k, m in models.items()})
        for name, get in getters.items():
            ev = evaluate(eval_df, feats, get, cut, a)
            ev["year"], ev["regime"], ev["repeat"] = T, name, rep
            details.append(ev)
            row = dict(repeat=rep, year=T, regime=name, **metrics(ev, a))
            if test_df is not None:
                if name == "Local":
                    vals = [eval_test_set(test_df, test[1], feats, local[k], a) for k in customers]
                    row["test_S1"], row["test_RMSE"] = np.mean([v[0] for v in vals]), np.mean(
                        [v[1] for v in vals]
                    )
                elif get(None) is not None:
                    row["test_S1"], row["test_RMSE"] = eval_test_set(test_df, test[1], feats, get(None), a)
            rows.append(row)
    return rows, details, comm


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default="CMAPSSData", help="folder with train/test/RUL_FD001.txt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--cycles-per-year", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=1, help="random engine->client assignments")
    ap.add_argument("--shuffle", action="store_true", help="random assignment even with --repeats 1")
    ap.add_argument("--seed", type=int, default=42)
    # labels, features and models
    ap.add_argument("--n-healthy", type=int, default=20)
    ap.add_argument("--n-faulty", type=int, default=50, help="faulty window of the classifier labels")
    ap.add_argument("--clf-trees", type=int, default=100)
    ap.add_argument("--clf-depth", type=int, default=5)
    ap.add_argument("--reg-trees", type=int, default=100)
    ap.add_argument("--reg-depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--n-bins", type=int, default=32)
    ap.add_argument("--consec", type=int, default=1, help="consecutive faulty flags = fault onset")
    ap.add_argument("--window", type=int, default=5, help="rolling-mean window (1 = raw sensors)")
    ap.add_argument("--rul-cap", type=float, default=125)
    ap.add_argument("--miss-horizon", type=float, default=30)
    ap.add_argument("--min-reg-rows", type=int, default=20)
    # differential privacy
    ap.add_argument("--dp-eps", type=float, nargs="*", default=[], help="per-year epsilon values to test")
    ap.add_argument("--dp-delta", type=float, default=1e-5)
    ap.add_argument("--dp-split", choices=["random", "hist"], default="random")
    ap.add_argument("--dp-unit", choices=["record", "engine"], default="record")
    ap.add_argument("--dp-rows-per-engine", type=int, default=30)
    ap.add_argument("--dp-lambda", type=float, default=5.0)
    ap.add_argument("--plot-year", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes for --repeats")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df_raw = C.load_fd(os.path.join(a.data, "train_FD001.txt"))
    test = None
    tp, rp = os.path.join(a.data, "test_FD001.txt"), os.path.join(a.data, "RUL_FD001.txt")
    if os.path.exists(tp) and os.path.exists(rp):
        r = np.loadtxt(rp)
        test = (C.load_fd(tp), {i + 1: float(v) for i, v in enumerate(np.atleast_1d(r))})

    if a.dp_eps:
        for eps in a.dp_eps:
            rho = rho_from_eps(eps, a.dp_delta)
            print(
                f"DP eps={eps:g}/year (delta={a.dp_delta}) -> after {a.years} yearly retrainings on "
                f"overlapping data: cumulative eps={eps_from_rho(a.years * rho, a.dp_delta):.2f}"
            )

    all_rows, all_det, all_comm = [], [], []
    t0 = time.time()
    if a.jobs > 1 and a.repeats > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = [ex.submit(run_once, df_raw, a, rep, test) for rep in range(a.repeats)]
            results = [f.result() for f in futs]
    else:
        results = [run_once(df_raw, a, rep, test) for rep in range(a.repeats)]
    for rows, det, comm in results:
        all_rows += rows
        all_det += det
        all_comm += comm
    print(f"{a.repeats} run(s) done ({time.time() - t0:.0f}s)")

    summ = pd.DataFrame(all_rows)
    summ.to_csv(os.path.join(a.out, "summary_all_repeats.csv"), index=False)
    pd.concat(all_det, ignore_index=True).to_csv(
        os.path.join(a.out, "per_engine_predictions.csv"), index=False
    )
    pd.DataFrame(all_comm).to_csv(os.path.join(a.out, "federated_communication.csv"), index=False)

    order = REGIME_ORDER + [r for r in summ["regime"].unique() if r not in REGIME_ORDER]
    metric_list = ["S1_flagged", "S1_all", "RMSE_all", "n_flagged", "n_missed"] + (
        ["test_S1", "test_RMSE"] if "test_S1" in summ else []
    )
    report = {}
    for mname in metric_list:
        g = summ.groupby(["regime", "year"])[mname]
        mean = g.mean().unstack().reindex(order)
        std = g.std().unstack().reindex(order)
        mean.to_csv(os.path.join(a.out, f"table_{mname}_mean.csv"))
        if a.repeats > 1:
            std.to_csv(os.path.join(a.out, f"table_{mname}_std.csv"))
        report[mname] = mean
        print(f"\n{mname} (mean over {a.repeats} run(s); lower is better except n_flagged)")
        print(mean.round(2).to_string())
        if mname in ("S1_flagged", "S1_all", "RMSE_all", "test_RMSE"):
            for ref in ("Local", "OEM model"):
                loc, fed = mean.loc[ref], mean.loc["Federated"]
                print(
                    f"Federated improvement over {ref} (%): "
                    + json.dumps(
                        {
                            int(k): round(float(v), 1)
                            for k, v in ((loc - fed) / loc * 100).items()
                            if np.isfinite(v)
                        }
                    )
                )
    make_plots(summ, order, a)
    print(f"\nOutputs in {os.path.abspath(a.out)}  ({time.time() - t0:.0f}s)")


def make_plots(summ, order, a):
    """Bar charts per year, and true against predicted RUL for --plot-year."""
    colors = ["#4472C4", "#70AD47", "#ED7D31", "#7F7F7F", "#A5A5A5", "#264478", "#9E480E"]
    for mname in ["S1_all", "S1_flagged", "RMSE_all"]:
        g = summ.groupby(["regime", "year"])[mname]
        mean, std = g.mean().unstack().reindex(order), g.std().unstack().reindex(order).fillna(0)
        years = [y for y in mean.columns if y > 1]
        fig, axes = plt.subplots(1, len(years), figsize=(3.3 * len(years), 3.6))
        for ax, T in zip(np.atleast_1d(axes), years):
            ax.bar(range(len(order)), mean[T].fillna(0), yerr=std[T], capsize=3, color=colors[: len(order)])
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, rotation=40, ha="right", fontsize=8)
            ax.set_title(f"End of year {T}")
        np.atleast_1d(axes)[0].set_ylabel(f"{mname} (lower = better)")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"bars_{mname}.png"), dpi=150)
        plt.close(fig)

    det = pd.read_csv(os.path.join(a.out, "per_engine_predictions.csv"))
    d = det[(det.regime == "Federated") & (det.year == a.plot_year) & det.flagged & (det.repeat == 0)]
    if len(d):
        d = d.sort_values("engine_id")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(d["engine_id"], d["true"], "o-", color="#ED7D31", label="True RUL")
        ax.plot(d["engine_id"], d["pred"], "o-", color="#A5A5A5", label="Predicted RUL")
        ax.set_xlabel("Engine ID")
        ax.set_ylabel("RUL (cycles)")
        ax.set_title(f"At T = {a.plot_year} years, Federated")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"true_vs_pred_federated_T{a.plot_year}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
