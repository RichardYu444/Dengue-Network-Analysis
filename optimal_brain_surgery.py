"""Optimal-Brain-Damage style edge saliency for the contact network.

LeCun, Denker & Solla (1989) rank parameters by the change in the loss
when a weight is set to zero, using a second-order Taylor expansion with
a diagonal Hessian:

    dL ~ g_e * dw_e + 1/2 * H_ee * dw_e^2,     dw_e = -w_e

Here the "parameters" are the edge weights A_ij and the "loss" is the
spectral radius lambda = rho(A), which sets the epidemic threshold
(for the bipartite human-mosquito network R0 is proportional to rho(A)).

For a simple Perron root with right/left eigenvectors A v = lambda v,
u^T A = lambda u^T normalised so that u^T v = 1, first- and second-order
eigenvalue perturbation theory give, for the edge e = (i -> j):

    g_e        = d lambda / d A_ij        = u_i v_j
    H_ee       = d2 lambda / d A_ij^2     = 2 u_i v_j S_ji
    H_(ij)(kl) = d2 lambda / dA_ij dA_kl  = u_i S_jk v_l + u_k S_li v_j

where S = (lambda I - A)^# is the group inverse (reduced resolvent) of
lambda I - A, computed as S = (lambda I - A + v u^T)^-1 - v u^T.

Unlike a trained network, the network is not at a stationary point of
lambda (g != 0), so besides the pure OBD saliency 1/2 H_ee w_e^2 we also
report the full second-order estimate -g_e w_e + 1/2 H_ee w_e^2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import nnls
from scipy.sparse.linalg import eigs


@dataclass
class PerronData:
    lam: float
    u: np.ndarray  # left eigenvector, u^T v = 1
    v: np.ndarray  # right eigenvector, ||v||_2 = 1
    S: np.ndarray  # group inverse of (lam I - A)


def _leading_eigvec(M, v0: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    # "LR" (largest real part) picks +rho rather than -rho, which has the
    # same modulus in a bipartite graph.
    vals, vecs = eigs(M, k=1, which="LR", v0=v0, tol=1e-12)
    lam = float(vals[0].real)
    vec = vecs[:, 0].real
    if vec.sum() < 0:
        vec = -vec
    return lam, vec


def perron(A: np.ndarray) -> PerronData:
    """Perron root, left/right eigenvectors and reduced resolvent of A."""
    A = np.asarray(A, dtype=float)
    A_sp = sp.csr_matrix(A)

    lam, v = _leading_eigvec(A_sp)
    _, u = _leading_eigvec(A_sp.T.tocsr())

    v = v / np.linalg.norm(v)
    uv = u @ v
    if abs(uv) < 1e-12:
        raise ValueError(
            "u^T v ~ 0: the Perron root is not simple, derivatives are undefined."
        )
    u = u / uv

    n = A.shape[0]
    P = np.outer(v, u)  # spectral projector onto the Perron direction
    S = np.linalg.inv(lam * np.eye(n) - A + P) - P

    return PerronData(lam=lam, u=u, v=v, S=S)


def edge_derivatives(
    A: np.ndarray,
    edges: np.ndarray | None = None,
    pd_: PerronData | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, PerronData]:
    """Gradient and diagonal Hessian of rho(A) w.r.t. each edge weight.

    Returns (edges, grad, hess_diag, perron_data); ``edges`` is an (m, 2)
    array of (source, target) indices.
    """
    A = np.asarray(A, dtype=float)
    if edges is None:
        edges = np.argwhere(A > 0)
    edges = np.asarray(edges, dtype=int)
    if pd_ is None:
        pd_ = perron(A)

    i, j = edges[:, 0], edges[:, 1]
    grad = pd_.u[i] * pd_.v[j]
    hess = 2.0 * grad * pd_.S[j, i]
    return edges, grad, hess, pd_


def hessian_block(
    A: np.ndarray,
    edges: np.ndarray,
    pd_: PerronData | None = None,
) -> np.ndarray:
    """Full Hessian of rho(A) restricted to the given edges, shape (m, m).

    Useful to check how much OBD's diagonal approximation ignores.
    """
    edges = np.asarray(edges, dtype=int)
    if pd_ is None:
        pd_ = perron(A)
    u, v, S = pd_.u, pd_.v, pd_.S
    i, j = edges[:, 0], edges[:, 1]

    # T[e, f] = u_i S_{j k} v_l  for e = (i, j), f = (k, l)
    T = u[i][:, None] * S[np.ix_(j, i)] * v[j][None, :]
    return T + T.T


def exact_removal_delta(
    A: np.ndarray,
    edges: np.ndarray,
    pd_: PerronData | None = None,
) -> np.ndarray:
    """Exact change rho(A without edge e) - rho(A), one edge at a time."""
    A = np.asarray(A, dtype=float)
    edges = np.asarray(edges, dtype=int)
    if pd_ is None:
        pd_ = perron(A)

    A_sp = sp.lil_matrix(A)
    delta = np.empty(len(edges))
    for k, (i, j) in enumerate(edges):
        w = A_sp[i, j]
        A_sp[i, j] = 0.0
        lam, _ = _leading_eigvec(A_sp.tocsr(), v0=pd_.v)
        A_sp[i, j] = w
        delta[k] = lam - pd_.lam
    return delta


def edge_saliency(net, exact: bool = False) -> pd.DataFrame:
    """OBD saliency table for every edge of a ``Network``.

    Columns
    -------
    grad      d rho / d w_e
    hess      d2 rho / d w_e^2 (diagonal Hessian entry)
    obd       1/2 * hess * w^2           (LeCun et al., assumes grad = 0)
    taylor1   -grad * w                  (first-order change on removal)
    taylor2   -grad * w + 1/2 * hess * w^2 (second-order change on removal)
    exact     exact rho change on removal (only if ``exact=True``)
    """
    A = net.matrix
    edges, grad, hess, pd_ = edge_derivatives(A)
    w = A[edges[:, 0], edges[:, 1]]

    df = pd.DataFrame(
        {
            "source": edges[:, 0],
            "target": edges[:, 1],
            "direction": np.where(edges[:, 0] < net.n_humans, "h->m", "m->h"),
            "weight": w,
            "grad": grad,
            "hess": hess,
            "obd": 0.5 * hess * w**2,
            "taylor1": -grad * w,
            "taylor2": -grad * w + 0.5 * hess * w**2,
        }
    )
    if exact:
        df["exact"] = exact_removal_delta(A, edges, pd_)
    df.attrs["rho"] = pd_.lam
    return df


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


# ---------------------------------------------------------------------------
# Outcome-objective OBS (generic, for a directed weight matrix K with rho(K) < 1
# or nilpotent K, so that (I - theta)^-1 exists).
#
#   f(theta) = 1/2 ||N_K - N_theta||_F^2,   N_theta = (I - theta)^-1
#
# dN/dtheta_ab = N[:, a] N[b, :], so the Gauss-Newton Hessian on the parameter
# pairs e = (a -> b), f = (c -> d) is
#   H[e, f] = (N^T N)[a, c] * (N N^T)[b, d]
# Restricted to the support of K (no new edges) and with theta >= 0 enforced by
# clipping. The exact Hessian adds a residual term that vanishes when theta = K.
# ---------------------------------------------------------------------------


def outcome_residual(K: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """R = N_K - N_theta."""
    n = K.shape[0]
    I = np.eye(n)
    return np.linalg.inv(I - K) - np.linalg.inv(I - theta)


def outcome_loss(K: np.ndarray, theta: np.ndarray) -> float:
    R = outcome_residual(K, theta)
    return 0.5 * float(np.sum(R * R))


def outcome_gradient(K: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Dense gradient df/dtheta = -(N^T R N^T), with N = (I - theta)^-1."""
    N = np.linalg.inv(np.eye(K.shape[0]) - theta)
    R = np.linalg.inv(np.eye(K.shape[0]) - K) - N
    return -(N.T @ R @ N.T)


def outcome_gn_hessian(theta: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Gauss-Newton Hessian restricted to the edges (rows[e] -> cols[e])."""
    N = np.linalg.inv(np.eye(theta.shape[0]) - theta)
    G = N.T @ N
    Q = N @ N.T
    return G[np.ix_(rows, rows)] * Q[np.ix_(cols, cols)]


def outcome_obs_prune(K: np.ndarray, n_keep: int, batch_frac: float = 0.05, ridge: float = 0.0):
    """Iterative outcome-objective OBS with compensation.

    Each step: recompute the GN Hessian H on the active edges at the current
    theta; saliency s_q = theta_q^2 / (2 [H^-1]_qq); remove the lowest
    ceil(batch_frac * active) edges as one batch; compensate the remaining
    active weights by delta = -H^-1[:, R] (H^-1[R, R])^-1 theta_R; clip negative
    values to 0 and deactivate them.

    Returns (theta, history). ``history`` rows: step, nnz, f, batch size,
    clipped count, clipped mass (sum of |negative values| before clipping).
    """
    K = np.asarray(K, dtype=float)
    rows, cols = np.nonzero(K)
    th = K[rows, cols].astype(float).copy()
    active = np.ones(len(rows), dtype=bool)
    n = K.shape[0]
    history = []
    step = 0
    while active.sum() > n_keep:
        A = np.flatnonzero(active)
        theta = np.zeros_like(K)
        theta[rows[A], cols[A]] = th[A]
        H = outcome_gn_hessian(theta, rows[A], cols[A])
        if ridge:
            H = H + ridge * np.mean(np.diag(H)) * np.eye(len(A))
        Hinv = np.linalg.inv(H)
        sal = th[A] ** 2 / (2.0 * np.diag(Hinv))
        m = min(max(1, int(np.ceil(batch_frac * len(A)))), len(A) - n_keep)
        Rl = np.argsort(sal, kind="stable")[:m]
        delta = -Hinv[:, Rl] @ np.linalg.solve(Hinv[np.ix_(Rl, Rl)], th[A][Rl])
        new = th[A] + delta
        new[Rl] = 0.0
        neg = new < 0
        neg[Rl] = False
        clipped_mass = float(-new[neg].sum())
        clipped_count = int(neg.sum())
        new[neg] = 0.0
        th[A] = new
        active[A[Rl]] = False
        active[A[neg]] = False
        theta = np.zeros_like(K)
        theta[rows[active], cols[active]] = th[active]
        history.append((step, int(active.sum()), outcome_loss(K, theta), m, clipped_count, clipped_mass))
        step += 1
    theta = np.zeros_like(K)
    theta[rows[active], cols[active]] = th[active]
    return theta, history


def outcome_refit_support(K: np.ndarray, support: np.ndarray, theta0: np.ndarray | None = None,
                          max_iter: int = 200, tol: float = 1e-12):
    """Refit the outcome objective on a fixed support (no deletions).

    Projected Gauss-Newton with backtracking: direction from the GN Hessian on
    the support, step accepted only if f decreases, theta clipped at 0.
    Entries clipped to 0 stay in the support but carry no weight; their count is
    returned. Stops when the relative decrease of f is <= tol or after max_iter.

    Returns (theta, info) with info keys: iters, f, f_hist, n_zero, converged.
    """
    K = np.asarray(K, dtype=float)
    support = np.asarray(support, dtype=bool)
    rows, cols = np.nonzero(support)
    n = K.shape[0]
    I = np.eye(n)
    start = K if theta0 is None else np.asarray(theta0, dtype=float)
    th = np.maximum(start[rows, cols], 0.0)

    def full(v):
        M = np.zeros((n, n))
        M[rows, cols] = v
        return M

    f = outcome_loss(K, full(th))
    f_hist = [f]
    Nk = np.linalg.inv(I - K)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        theta = full(th)
        N = np.linalg.inv(I - theta)
        R = Nk - N
        g = -(N.T @ R @ N.T)[rows, cols]
        H = outcome_gn_hessian(theta, rows, cols)
        try:
            d = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            d = -g
        step, accepted = 1.0, False
        while step > 1e-10:
            cand = np.maximum(th + step * d, 0.0)
            f_new = outcome_loss(K, full(cand))
            if f_new <= f:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = True  # no decrease along the Newton direction: stationary to numerical precision
            break
        decrease = f - f_new
        th, f = cand, f_new
        f_hist.append(f)
        if decrease <= tol * max(f, 1e-300):
            converged = True
            break
    info = {"iters": it, "f": f, "f_hist": f_hist, "n_zero": int(np.sum(th == 0)), "converged": converged}
    return full(th), info
