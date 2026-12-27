"""Quick test on synthetic data: federated training equals centralized training when the bin
edges are shared, and the error grows as the privacy budget shrinks.

  python sanity_check.py
"""

import numpy as np
from fl_server import GBDTParams, train_federated_gbdt
from dp import rho_from_eps, noise_multiplier

rng = np.random.default_rng(0)
X = rng.normal(size=(4000, 6))
y_reg = 3 * X[:, 0] - 2 * (X[:, 1] > 0) + X[:, 2] ** 2 + rng.normal(0, 0.3, 4000)
y_clf = (X[:, 0] + X[:, 1] ** 2 + rng.normal(0, 0.5, 4000) > 1).astype(float)
splits = np.array_split(np.arange(4000), 5)

for obj, y in [("reg", y_reg), ("binary", y_clf)]:
    p = GBDTParams(objective=obj, n_trees=60, max_depth=4)
    central = train_federated_gbdt([(X, y)], p)
    fed = train_federated_gbdt([(X[s], y[s]) for s in splits], p, edges=central.edges)
    diff = np.abs(central.predict(X) - fed.predict(X)).max()
    assert diff < 1e-8, "federated must be lossless vs centralized on identical bins"
    q = (
        (lambda m: np.sqrt(np.mean((m.predict(X) - y) ** 2)))
        if obj == "reg"
        else (lambda m: np.mean((m.predict(X) > 0.5) == y))
    )
    line = f"[{obj:6s}] max|central-fed|={diff:.1e}  non-DP {q(fed):.3f}"
    for eps in [10, 1]:
        k = noise_multiplier(rho_from_eps(eps, 1e-5), 60, 4, 6, "random")
        cg, ch = (1.0, 1.0) if obj == "reg" else (1.0, 0.25)
        pd_ = GBDTParams(
            objective=obj,
            n_trees=60,
            max_depth=4,
            split_mode="random",
            reg_lambda=5,
            clip_g=cg,
            clip_h=ch,
            sigma_g=k * cg,
            sigma_h=k * ch,
            y_scale=5.0 if obj == "reg" else 1.0,
        )
        m = train_federated_gbdt(
            [(X[s], y[s]) for s in splits], pd_, edges=central.edges, base_score=float(np.mean(y))
        )
        line += f" | DP eps={eps}: {q(m):.3f}"
    print(line + ("  (RMSE, std(y)=%.2f)" % y.std() if obj == "reg" else "  (accuracy)"))
print("OK")
