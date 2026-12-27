"""Privacy accounting in zero-concentrated differential privacy (zCDP).

A Gaussian release with L2 sensitivity S and noise std sigma costs rho = S^2 / (2 sigma^2).
Costs add up over releases, and eps = rho + 2 sqrt(rho ln(1/delta)).

The noise std is sigma = kappa * C, with C the clipping bound of the gradients or hessians.
Cost of one tree (one gradient and one hessian release per query):
  random splits  1 / kappa^2                   only the leaf sums are released
  hist splits    (max_depth + 1) d / kappa^2   histograms of all d features at every level

Unit of privacy: one record, i.e. one cycle of one engine (add/remove neighbours). Engine
lifetimes and failure status are treated as known.
"""

import math


def rho_from_eps(eps, delta):
    """zCDP budget rho that corresponds to (eps, delta)."""
    L = math.log(1.0 / delta)
    return (math.sqrt(L + eps) - math.sqrt(L)) ** 2


def eps_from_rho(rho, delta):
    """eps guaranteed by a total zCDP cost rho at the given delta."""
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def queries_per_model(n_trees, max_depth, n_features, split_mode):
    """Number of noisy releases that involve one record."""
    return n_trees * ((max_depth + 1) * n_features if split_mode == "hist" else 1)


def noise_multiplier(rho, n_trees, max_depth, n_features, split_mode, rows_per_unit=1):
    """kappa that spends exactly rho on one model. rows_per_unit > 1 protects a group of rows,
    for example all rows of one engine."""
    q = queries_per_model(n_trees, max_depth, n_features, split_mode)
    return rows_per_unit * math.sqrt(q / rho)
