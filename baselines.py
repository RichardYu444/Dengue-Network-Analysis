"""Data-only baselines for pruning a next-generation matrix K.

Both baselines see only weekly case counts, never the black-box K:

- ``stability_scores`` + ``backbone``: a "minimum viable graph". Every target j is regressed
  on the lagged counts of its candidate sources by NNLS, over bootstrap resamples of the weeks.
  An edge scores the q-quantile of its bootstrap coefficient, so with q = 0.1 it scores > 0 only
  if it is positive in at least 90 % of resamples. The top-scoring edges are refitted on all weeks.
- ``type_level``: the coarsest graph. One weight per (source type -> target type) block, fitted
  on summed lagged counts, i.e. all simulated graphs compressed to their shared type structure.

Model: y_j(t) ~ nu + sum_i K_ij y_i(t-1). The intercept (imported cases) is fitted as a nuisance
and discarded, so only the matrix part is returned.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def nnls_fit(X: np.ndarray, Y: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Per target j: NNLS of Y[:, j] on [1, X[:, support[:, j]]]. Returns K_hat (n_src, n_tgt)."""
    W = np.zeros(support.shape)
    ones = np.ones((len(X), 1))
    for j in range(support.shape[1]):
        a = np.flatnonzero(support[:, j])
        if len(a):
            W[a, j] = nnls(np.hstack([ones, X[:, a]]), Y[:, j])[0][1:]
    return W


def stability_scores(X, Y, allowed, n_boot: int = 100, q: float = 0.1, rng=None):
    """Bootstrap NNLS over the allowed pairs. Returns (q-quantile, mean) of each coefficient.

    Rows (X_t, Y_t) are resampled independently (pairs bootstrap), which is valid when weeks are
    conditionally independent given the previous week; real data may need a moving-block bootstrap.
    """
    rng = np.random.default_rng(rng)
    W = np.empty((n_boot,) + allowed.shape)
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        W[b] = nnls_fit(X[idx], Y[idx], allowed)
    return np.quantile(W, q, axis=0), W.mean(axis=0)


def backbone(X, Y, score, mean, n_keep: int) -> np.ndarray:
    """Keep the n_keep pairs with the highest score (ties broken by mean) and refit them by NNLS."""
    keep = np.lexsort((-mean.ravel(), -score.ravel()))[:n_keep]  # lexsort: last key is primary
    support = np.zeros(score.shape, dtype=bool)
    support.flat[keep] = True
    return nnls_fit(X, Y, support)


def type_level(X, Y, types) -> np.ndarray:
    """K_ij = b for every source i of another type than target j, one b per target type."""
    types = np.asarray(types)
    K = np.zeros((X.shape[1], Y.shape[1]))
    for t in np.unique(types):
        src, tgt = types != t, types == t
        pressure = np.tile(X[:, src].sum(1), tgt.sum())  # target-major, matches Y[:, tgt].T.ravel()
        A = np.column_stack([np.ones_like(pressure), pressure])
        K[np.ix_(src, tgt)] = nnls(A, Y[:, tgt].T.ravel())[0][1]
    return K
