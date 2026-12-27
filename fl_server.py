"""Server side of the federated GBDT, and the training loop.

In every boosting round the server adds up the statistics of all participants and grows one
global tree. Without noise and with the same bin edges, the result equals centralized training.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from fl_client import FLClient


@dataclass
class GBDTParams:
    """Settings of one model. The clip_* and sigma_* fields are used in the private mode."""

    objective: str = "reg"  # "reg" | "binary"
    n_trees: int = 100
    max_depth: int = 4
    learning_rate: float = 0.1
    reg_lambda: float = 1.0
    gamma: float = 0.0
    min_child_weight: float = 1.0
    n_bins: int = 32
    split_mode: str = "hist"  # "hist" (best gain) | "random" (data-independent)
    y_scale: float = 1.0  # regression targets are divided by this
    clip_g: Optional[float] = None  # gradient clipping bound C_g
    clip_h: Optional[float] = None  # hessian clipping bound C_h
    sigma_g: float = 0.0  # noise std of the aggregated gradient sums
    sigma_h: float = 0.0  # noise std of the aggregated hessian sums
    seed: int = 0


class CommLog:
    """Counts the exchanges and the numbers sent in each direction."""

    def __init__(self):
        self.rounds = self.floats_up = self.floats_down = 0

    def as_dict(self):
        return dict(rounds=self.rounds, floats_up=self.floats_up, floats_down=self.floats_down)


class Tree:
    """Binary regression tree stored as arrays; left == -1 marks a leaf."""

    def __init__(self, feature, thr_value, left, right, value):
        self.feature = np.asarray(feature, int)
        self.thr_value = np.asarray(thr_value, float)
        self.left = np.asarray(left, int)
        self.right = np.asarray(right, int)
        self.value = np.asarray(value, float)

    def predict(self, X):
        node = np.zeros(len(X), int)
        while True:
            internal = self.left[node] >= 0
            if not internal.any():
                return self.value[node]
            idx = np.where(internal)[0]
            nd = node[idx]
            go_left = X[idx, self.feature[nd]] < self.thr_value[nd]
            node[idx] = np.where(go_left, self.left[nd], self.right[nd])


class FedGBDTModel:
    """Trained model: initial prediction plus the sum of all trees."""

    def __init__(self, trees, base, params, edges, feature_names, comm):
        self.trees, self.base, self.params = trees, base, params
        self.edges, self.feature_names, self.comm = edges, feature_names, comm

    def predict_margin(self, X):
        X = np.asarray(X, float)
        out = np.full(len(X), self.base)
        for t in self.trees:
            out += t.predict(X)
        return out

    def predict(self, X):
        """Fault probability ("binary") or predicted target ("reg")."""
        m = self.predict_margin(X)
        if self.params.objective == "binary":
            return 1.0 / (1.0 + np.exp(-m))
        return m * self.params.y_scale

    def feature_importance(self):
        """Share of all splits that use each feature."""
        imp = np.zeros(len(self.edges))
        for t in self.trees:
            for f, l in zip(t.feature, t.left):
                if l >= 0:
                    imp[f] += 1
        return imp / max(imp.sum(), 1)


def _best_split(Gk, Hk, Gt, Ht, p, edges, rel_tol=1e-9):
    """Split with the largest gain, as (feature, bin), or None.

    Gains within rel_tol of the best count as ties and go to the lowest feature and bin.
    Otherwise rounding could break a tie differently in federated and centralized training."""
    lam = p.reg_lambda
    parent = Gt**2 / (Ht + lam)
    cands = []
    for j, e in enumerate(edges):
        ne = len(e)
        if ne == 0:
            continue
        GL, HL = np.cumsum(Gk[j, :ne]), np.cumsum(Hk[j, :ne])
        GR, HR = Gt - GL, Ht - HL
        gain = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - parent) - p.gamma
        gain[(HL < p.min_child_weight) | (HR < p.min_child_weight)] = -np.inf
        cands.append((j, gain))
    if not cands:
        return None
    gmax = max(float(g.max()) for _, g in cands)
    if not gmax > 0.0:
        return None
    thr = gmax - rel_tol * abs(gmax)
    for j, gain in cands:
        ok = np.where(gain >= thr)[0]
        if len(ok):
            return j, int(ok[0])
    return None


def _build_tree(clients, edges, p, rng, log):
    """Grow one tree level by level from the aggregated statistics."""
    feat, thr, left, right, value = [-1], [0.0], [-1], [-1], [0.0]
    active = [0]
    splittable = [j for j, e in enumerate(edges) if len(e) > 0]
    for depth in range(p.max_depth + 1):
        if not active:
            break
        G = H = None
        # Random splits need no data, so only the leaf sums are uploaded (one release per tree).
        upload = p.split_mode == "hist" or depth == p.max_depth or not splittable
        if upload:
            for c in clients:
                if p.split_mode == "hist":
                    g_, h_ = c.histograms(active, p.n_bins)
                else:
                    g_, h_ = c.node_sums(active)
                G = g_ if G is None else G + g_
                H = h_ if H is None else H + h_
                log.floats_up += np.size(g_) + np.size(h_)
        log.rounds += 1

        splits, nxt = {}, []
        for k, nid in enumerate(active):
            if not upload:
                Gt = Ht = 0.0
            elif p.split_mode == "hist":
                Gt, Ht = G[k, 0].sum(), H[k, 0].sum()
            else:
                Gt, Ht = G[k], H[k]
            best = None
            if depth < p.max_depth:
                if p.split_mode == "hist":
                    best = _best_split(G[k], H[k], Gt, Ht, p, edges)
                elif splittable:
                    j = splittable[rng.integers(len(splittable))]
                    best = (j, int(rng.integers(len(edges[j]))))
            if best is None:
                value[nid] = -p.learning_rate * Gt / (max(Ht, 0.0) + p.reg_lambda)
            else:
                f, b = best
                l, r = len(feat), len(feat) + 1
                for lst, v in ((feat, -1), (thr, 0.0), (left, -1), (right, -1), (value, 0.0)):
                    lst.extend([v, v])
                feat[nid], thr[nid], left[nid], right[nid] = f, edges[f][b], l, r
                splits[nid] = (f, b, l, r)
                nxt += [l, r]
        for c in clients:
            c.apply_splits(splits)
            log.floats_down += 4 * len(splits)
        active = nxt
    return Tree(feat, thr, left, right, value)


def merged_quantile_edges(clients, n_bins, log=None):
    """Common bin edges: average of the local quantiles, weighted by sample size."""
    sk = [c.quantile_sketch(n_bins) for c in clients]
    w = np.array([n for _, n in sk], float)
    Q = sum(wi * q for wi, (q, _) in zip(w, sk)) / w.sum()
    if log is not None:
        log.floats_up += sum(q.size for q, _ in sk)
    return [np.unique(Q[j]) for j in range(Q.shape[0])]


def train_federated_gbdt(client_data, params: GBDTParams, edges=None, base_score=None, feature_names=None):
    """Train one GBDT model.

    client_data        list of (X, y), one per participant; a single entry gives local or
                       centralized training
    edges, base_score  public bin edges and initial prediction, required in the private mode

    In the private mode every participant takes part; one without rows uploads only noise."""
    dp = params.sigma_g > 0 or params.sigma_h > 0
    if dp and (edges is None or base_score is None):
        raise ValueError("DP training needs public edges and base_score")
    clients = [
        FLClient(X, np.asarray(y, float) / (params.y_scale if params.objective == "reg" else 1.0), f"c{i}")
        for i, (X, y) in enumerate(client_data)
        if dp or len(y) > 0
    ]
    if not any(c.n for c in clients):
        raise ValueError("no participant has data")
    log = CommLog()
    rng = np.random.default_rng(params.seed)

    if base_score is None:
        stats = [c.summary_stats() for c in clients]
        mean = sum(s[1] for s in stats) / sum(s[0] for s in stats)
        log.floats_up += 2 * len(clients)
    else:
        mean = base_score / (params.y_scale if params.objective == "reg" else 1.0)
    if params.objective == "binary":
        mean = min(max(mean, 1e-4), 1 - 1e-4)
        base = float(np.log(mean / (1 - mean)))
    else:
        base = float(mean)

    if edges is None:
        edges = merged_quantile_edges(clients, params.n_bins, log)
    log.floats_down += sum(len(e) for e in edges)

    for i, c in enumerate(clients):
        c.setup(edges, base, params, len(clients), i)

    trees = []
    for _ in range(params.n_trees):
        for c in clients:
            c.begin_tree()
        tree = _build_tree(clients, edges, params, rng, log)
        for c in clients:
            c.end_tree(tree.value)
        trees.append(tree)
    return FedGBDTModel(trees, base, params, edges, feature_names, log)
