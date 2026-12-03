"""Optimal-brain-surgery (OBS) pruning of a fitted next-generation matrix K.

The black-box matrix K is pruned edge by edge so that the pruned predictions X @ K_hat
stay close to the unpruned predictions X @ K on lagged weekly counts X.
Helpers: damped_hessian, nnls_refit, obs_prune.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


# ------------------------------------------------------------
# OBS pruning of a fitted next-generation matrix (post-training, OBC-style)
# ------------------------------------------------------------
# K[i, j] = expected cases i generates in j one week later (black box, not refitted).
# Pruning keeps the predicted cases X @ K close on lagged weekly counts X (weeks x nodes):
#   L_j(k) = 1/2 (K[:, j] - k)^T H (K[:, j] - k),   H = X^T X + lam * mean(diag(X^T X)) * I,
# one quadratic per target column j (as OBC per output row). It is minimised at k = K[:, j],
# so g = 0 and the OBS step is exact on the active set.


def damped_hessian(X: np.ndarray, lam: float) -> np.ndarray:
    G = X.T @ X
    return G + lam * np.mean(np.diag(G)) * np.eye(G.shape[0])


def nnls_refit(K: np.ndarray, H: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Columnwise argmin_{k >= 0, supp(k) in support[:, j]} L_j(k)."""
    R = np.linalg.cholesky(H).T  # L_j(k) = 1/2 ||R (K_j - k)||^2
    out = np.zeros_like(K, dtype=float)
    for j in range(K.shape[1]):
        a = np.flatnonzero(support[:, j])
        if len(a):
            out[a, j] = nnls(R[:, a], R @ K[:, j])[0]
    return out


def obs_prune(K, H, n_keep, allowed=None):
    """Greedy OBS on K until it has at most n_keep nonzero edges.

    Column j may use the sources in allowed[:, j] (default: K's own support). Allowed pairs
    with zero weight are idle slots: they are not pruned directly but receive compensation, so
    new edges (e.g. human -> human) can appear. After a column's first NNLS refit its zero-valued
    slots leave the active set, so it can no longer gain new edges. Compensation is the OBS update
    dk = -k_q H_A^-1 e_q / [H_A^-1]_qq over the active set A; if it makes an entry negative
    the column is refitted by NNLS on A (expected cases cannot be negative) and A shrinks to
    the positive support, so later OBS steps stay exact. Returns (K_hat, info).
    """
    K = np.asarray(K, dtype=float)
    n = K.shape[0]
    allowed = (K > 0) if allowed is None else (allowed | (K > 0))
    act = [np.flatnonzero(allowed[:, j]) for j in range(n)]
    Hinv = [np.linalg.inv(H[np.ix_(a, a)]) for a in act]
    w = [K[a, j].copy() for j, a in enumerate(act)]
    R = np.linalg.cholesky(H).T
    n_nnls = n_steps = 0

    def best(j):  # cheapest nonzero edge of column j: (saliency, position in act[j])
        nz = np.flatnonzero(w[j])
        if len(nz) == 0:
            return np.inf, -1
        s = w[j][nz] ** 2 / (2 * np.diag(Hinv[j])[nz])
        return s.min(), nz[np.argmin(s)]

    cand = [best(j) for j in range(n)]
    while sum(np.count_nonzero(v) for v in w) > n_keep:
        j = int(np.argmin([c[0] for c in cand]))
        q = cand[j][1]
        Hi, v = Hinv[j], w[j]
        v = v - v[q] * Hi[:, q] / Hi[q, q]                       # OBS compensation
        Hi = Hi - np.outer(Hi[:, q], Hi[q]) / Hi[q, q]           # remove q from the active set
        keep = np.arange(len(v)) != q
        act[j], Hinv[j], v = act[j][keep], Hi[np.ix_(keep, keep)], v[keep]
        if (v < -1e-12).any():
            # Constrained: NNLS on A, then keep only the positive support, where g = 0 again,
            # so the next OBS step on this column is exact.
            v = nnls(R[:, act[j]], R @ K[:, j])[0]
            pos = v > 1e-12
            act[j], v = act[j][pos], v[pos]
            Hinv[j] = np.linalg.inv(H[np.ix_(act[j], act[j])]) if pos.any() else np.zeros((0, 0))
            n_nnls += 1
        v[np.abs(v) < 1e-12] = 0.0
        w[j] = v
        cand[j] = best(j)
        n_steps += 1

    K_hat = np.zeros_like(K)
    for j, a in enumerate(act):
        K_hat[a, j] = w[j]
    return K_hat, {"n_nnls": n_nnls, "n_steps": n_steps}
