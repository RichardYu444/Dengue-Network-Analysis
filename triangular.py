"""Triangular approximation of a non-negative directed weight matrix.

A node order is chosen from the matrix alone. With the order fixed, weight on
backward edges (j before i in the order, for an edge i -> j) is either dropped
(DROP) or folded into the diagonal of the target (FOLD), which keeps each
column's inflow. The result is upper triangular in the chosen order, so it has
no cycles other than self-loops.

Order: nodes sorted by net outflow (out-strength minus in-strength, descending),
then single-node insertion moves that increase the forward (i-before-j) weight.
"""

from __future__ import annotations

import numpy as np


def kept_share(K: np.ndarray, order: np.ndarray) -> float:
    """Share of total weight on forward edges (i before j in ``order``)."""
    K = np.asarray(K, dtype=float)
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order))
    return float(K[pos[:, None] < pos[None, :]].sum() / K.sum())


def net_outflow_insertion_order(K: np.ndarray, sweeps: int = 20) -> np.ndarray:
    """Net-outflow order refined by single-node insertion moves (uses K only)."""
    K = np.asarray(K, dtype=float)
    order = list(np.argsort(-(K.sum(1) - K.sum(0)), kind="stable"))
    for _ in range(sweeps):
        improved = False
        for v in list(order):
            rest = [u for u in order if u != v]
            out_w, in_w = K[v, rest], K[rest, v]
            # gain of inserting v at position p: weight rest[:p] -> v plus v -> rest[p:]
            score = np.r_[0.0, np.cumsum(in_w)] + np.r_[np.cumsum(out_w[::-1])[::-1], 0.0]
            p = int(np.argmax(score))
            new = rest[:p] + [v] + rest[p:]
            if new != order and _forward_weight(K, new) > _forward_weight(K, order) + 1e-12:
                order, improved = new, True
        if not improved:
            break
    return np.asarray(order, dtype=int)


def _forward_weight(K: np.ndarray, order) -> float:
    pos = np.empty(len(order), dtype=int)
    pos[np.asarray(order)] = np.arange(len(order))
    return float(K[pos[:, None] < pos[None, :]].sum())


def triangular_drop(K: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Keep forward edges only; self-loops are dropped too."""
    K = np.asarray(K, dtype=float)
    pos = np.empty(len(order), dtype=int)
    pos[np.asarray(order)] = np.arange(len(order))
    return np.where(pos[:, None] < pos[None, :], K, 0.0)


def triangular_fold(K: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Keep forward edges; add each node's dropped incoming weight to its diagonal."""
    K = np.asarray(K, dtype=float)
    pos = np.empty(len(order), dtype=int)
    pos[np.asarray(order)] = np.arange(len(order))
    T = np.where(pos[:, None] < pos[None, :], K, 0.0)
    backward = np.where(pos[:, None] > pos[None, :], K, 0.0)  # i after j, edge i -> j
    T[np.diag_indices_from(T)] += backward.sum(0)
    return T
