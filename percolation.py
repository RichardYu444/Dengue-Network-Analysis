"""Percolation measures for the directed human-mosquito contact network.

All functions take an adjacency matrix A (rows = sources, columns =
targets, humans first) and use only its topology (A > 0), so they apply
unchanged to pruned matrices.

Infection alternates human -> mosquito -> human. Following an edge into a
node of type X reaches, on average, b_X onward edges (size-biased by
in-degree):

    b_X = sum_{i in X} k_in_i k_out_i / sum_{i in X} k_in_i

and kappa = b_H * b_M is the mean number of humans reached per human per
cycle. In the tree-like (mean-field) approximation a giant strongly
connected component exists iff kappa > 1; for sparse random digraphs
rho(B)^2 ~ kappa, with B the binary adjacency matrix. Keeping each edge
independently with probability p gives p^2 * kappa, so the random-removal
threshold is p_c = 1 / sqrt(kappa).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigs


def _binary(A) -> np.ndarray:
    return (np.asarray(A) > 0).astype(float)


def branching_factors(A, n_humans: int) -> tuple[float, float]:
    """(b_H, b_M); a side with no incoming edges has branching 0."""
    B = _binary(A)
    k_in, k_out = B.sum(axis=0), B.sum(axis=1)

    def b(nodes: slice) -> float:
        denom = k_in[nodes].sum()
        return float((k_in[nodes] * k_out[nodes]).sum() / denom) if denom > 0 else 0.0

    return b(slice(0, n_humans)), b(slice(n_humans, None))


def kappa(A, n_humans: int) -> float:
    """Percolation parameter: mean humans reached per human per H->M->H cycle."""
    b_H, b_M = branching_factors(A, n_humans)
    return b_H * b_M


def spectral_radius(A) -> float:
    """Leading eigenvalue of A as given (pass _binary(A) for the topological one).

    "LR" picks +rho rather than -rho, which has the same modulus in a
    bipartite graph.
    """
    M = sp.csr_matrix(A, dtype=float)
    if M.shape[0] <= 500:  # dense is exact and fast; ARPACK needs k < N - 1 and can fail on degenerate spectra
        return float(np.linalg.eigvals(M.toarray()).real.max())
    return float(eigs(M, k=1, which="LR")[0][0].real)


def core_fraction(A) -> float:
    """Fraction of nodes with k_in > 0 and k_out > 0: the ceiling for any SCC."""
    B = _binary(A)
    return float(np.mean((B.sum(axis=0) > 0) & (B.sum(axis=1) > 0)))


def giant_scc_fraction(A) -> float:
    """Size of the largest strongly connected component / number of nodes.

    Accepts a dense or scipy.sparse matrix.
    """
    G = sp.csr_matrix(A) > 0
    _, labels = connected_components(G, directed=True, connection="strong")
    return float(np.bincount(labels).max() / len(labels))


def bond_percolation_sweep(A, ps, reps: int = 10, seed=0) -> np.ndarray:
    """Giant-SCC fraction after keeping each edge with probability p.

    Returns an array of shape (len(ps), reps). ``seed`` is passed to
    ``np.random.default_rng`` (an int or a Generator). Accepts a dense or
    scipy.sparse matrix.
    """
    rng = np.random.default_rng(seed)
    M = sp.csr_matrix(A)
    M.sum_duplicates()  # canonical form: edges in row-major order
    coo = M.tocoo()
    pos = coo.data > 0
    rows, cols = coo.row[pos], coo.col[pos]
    n = M.shape[0]
    out = np.empty((len(ps), reps))
    for a, p in enumerate(ps):
        for r in range(reps):
            keep = rng.random(len(rows)) < p
            K = sp.csr_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(n, n))
            out[a, r] = giant_scc_fraction(K)
    return out
