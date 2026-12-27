"""Participant side of the federated GBDT.

Raw rows never leave this object. It returns only aggregates: counts and label sums, local
quantiles, gradient/hessian histograms or leaf sums, clipped and noised in the private mode.
"""

import numpy as np


def grad_hess(objective, margin, y):
    """First and second derivatives of the log-loss ("binary") or the squared error ("reg")."""
    if objective == "binary":
        p = 1.0 / (1.0 + np.exp(-margin))
        return p - y, np.maximum(p * (1.0 - p), 1e-6)
    return margin - y, np.ones_like(y)


class FLClient:
    def __init__(self, X, y, name="client"):
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)
        self.n = len(self.y)
        self.name = name

    def summary_stats(self):
        """Count and label sum, for the initial prediction (non-private mode)."""
        return self.n, float(self.y.sum())

    def quantile_sketch(self, n_bins):
        """Local feature quantiles, for the common bin edges (non-private mode)."""
        qs = np.linspace(0, 1, n_bins + 1)[1:-1]
        return np.quantile(self.X, qs, axis=0).T, self.n

    def setup(self, edges, base, params, n_clients, client_seed):
        """Bin the local features and prepare predictions and noise."""
        self.B = np.column_stack(
            [np.searchsorted(e, self.X[:, j], side="right") for j, e in enumerate(edges)]
        ).astype(np.int64)
        self.p = params
        self.margin = np.full(self.n, base)
        # Fixed seed for reproducibility; a deployment needs secret, secure randomness.
        self.rng = np.random.default_rng([params.seed, client_seed + 1])
        # Shares of sigma^2 / (n - 1): the full sigma^2 remains even after a participant
        # (such as the OEM, which runs the server) subtracts its own share.
        self.noise_scale = 1.0 / np.sqrt(max(n_clients - 1, 1))

    def begin_tree(self):
        """Update and clip the local gradients and hessians."""
        self.g, self.h = grad_hess(self.p.objective, self.margin, self.y)
        if self.p.clip_g is not None:
            self.g = np.clip(self.g, -self.p.clip_g, self.p.clip_g)
        if self.p.clip_h is not None:
            self.h = np.clip(self.h, 0.0, self.p.clip_h)
        self.node = np.zeros(self.n, int)

    def _active_positions(self, active):
        """Position of each row's node in `active`, and a mask of the rows that are in one."""
        size = max(max(active), int(self.node.max(initial=0))) + 1
        lut = np.full(size, -1)
        lut[active] = np.arange(len(active))
        pos = lut[self.node]
        return pos, pos >= 0

    def _noise(self, shape, sigma):
        if sigma <= 0:
            return 0.0
        return self.rng.normal(0.0, sigma * self.noise_scale, shape)

    def histograms(self, active, nb):
        """Sums of g and h per node, feature and bin."""
        pos, m = self._active_positions(active)
        pos, g, h, B = pos[m], self.g[m], self.h[m], self.B[m]
        A, d = len(active), self.B.shape[1]
        G = np.zeros((A, d, nb))
        H = np.zeros((A, d, nb))
        for j in range(d):
            idx = pos * nb + B[:, j]
            G[:, j, :] = np.bincount(idx, weights=g, minlength=A * nb).reshape(A, nb)
            H[:, j, :] = np.bincount(idx, weights=h, minlength=A * nb).reshape(A, nb)
        return G + self._noise(G.shape, self.p.sigma_g), H + self._noise(H.shape, self.p.sigma_h)

    def node_sums(self, active):
        """Sums of g and h per node."""
        pos, m = self._active_positions(active)
        A = len(active)
        G = np.bincount(pos[m], weights=self.g[m], minlength=A)
        H = np.bincount(pos[m], weights=self.h[m], minlength=A)
        return G + self._noise(G.shape, self.p.sigma_g), H + self._noise(H.shape, self.p.sigma_h)

    def apply_splits(self, splits):
        """Send the local rows to the child nodes."""
        for nid, (f, b, l, r) in splits.items():
            m = self.node == nid
            left = self.B[:, f] <= b
            self.node[m & left] = l
            self.node[m & ~left] = r

    def end_tree(self, leaf_values):
        """Add the finished tree to the local predictions."""
        self.margin += leaf_values[self.node]
