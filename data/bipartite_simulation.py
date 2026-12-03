from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd


with open("config.json", "r") as f:
    config = json.load(f)

seed = config["network"]["seed"]
np.random.seed(seed)


class Network:
    def __init__(
        self,
        n_humans: int,
        n_mosquitoes: int,
        matrix: np.ndarray | None = None,
        *,
        degree_h_to_m: str = "poisson",
        degree_param_h_to_m: float = 2.0,
        weight_h_to_m: str = "poisson",
        weight_param_h_to_m: float = 1.0,
        degree_m_to_h: str = "poisson",
        degree_param_m_to_h: float = 2.0,
        weight_m_to_h: str = "poisson",
        weight_param_m_to_h: float = 1.0,
    ):
        self.n_humans = n_humans
        self.n_mosquitoes = n_mosquitoes
        self.n = n_humans + n_mosquitoes

        self.humans = np.arange(n_humans)
        self.mosquitoes = np.arange(n_humans, self.n)

        if matrix is None:
            A = np.zeros((self.n, self.n), dtype=float)

            # Humans -> mosquitoes
            A[:n_humans, n_humans:] = self._sample_matrix(
                n_humans,
                n_mosquitoes,
                degree_h_to_m,
                degree_param_h_to_m,
                weight_h_to_m,
                weight_param_h_to_m,
            )

            # Mosquitoes -> humans
            A[n_humans:, :n_humans] = self._sample_matrix(
                n_mosquitoes,
                n_humans,
                degree_m_to_h,
                degree_param_m_to_h,
                weight_m_to_h,
                weight_param_m_to_h,
            )

            self.matrix = A
        else:
            matrix = np.asarray(matrix, dtype=float)

            if matrix.shape != (self.n, self.n):
                raise ValueError(
                    f"Adjacency matrix must have shape "
                    f"({self.n}, {self.n}), got {matrix.shape}"
                )

            self.matrix = matrix.copy()

        self.edges = self.matrix_to_edges()

        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(
            (int(h), {"type": "human"}) for h in self.humans
        )
        self.graph.add_nodes_from(
            (int(m), {"type": "mosquito"}) for m in self.mosquitoes
        )
        self.graph.add_weighted_edges_from(self.edges)

    @staticmethod
    def _sample_matrix(
        n_in: int,
        n_out: int,
        degree: str,
        degree_param: float,
        weight: str,
        weight_param: float,
    ) -> np.ndarray:
        if degree == "poisson":
            return poisson_matrix(
                n_in, n_out, degree_param, weight, weight_param
            )
        elif degree == "pareto":
            return pareto_matrix(
                n_in, n_out, degree_param, weight, weight_param
            )
        else:
            raise ValueError(f"Unknown degree distribution: {degree!r}")

    def matrix_to_edges(self) -> list[tuple[int, int, float]]:
        sources, targets = np.nonzero(self.matrix)
        weights = self.matrix[sources, targets]

        return [
            (int(i), int(j), float(w))
            for i, j, w in zip(sources, targets, weights)
            if w > 0
        ]


# ------------------------------------------------------------
# Sampling edge weights
# ------------------------------------------------------------

def _sample_weights(
    n: int,
    kind: str,
    param: float,
) -> np.ndarray:
    if n == 0:
        return np.array([], dtype=float)

    if kind in ("ones", "constant"):
        return np.ones(n, dtype=float)

    if kind == "poisson":
        if param < 0:
            raise ValueError("Poisson weight parameter must be nonnegative.")
        return np.maximum(
            np.random.poisson(param, size=n), 1
        ).astype(float)

    if kind == "pareto":
        if param <= 0:
            raise ValueError("Pareto weight parameter must be positive.")
        return (np.random.pareto(param, size=n) + 1.0).astype(float)

    raise ValueError(f"Unknown weight distribution: {kind!r}")


# ------------------------------------------------------------
# Degree distributions and adjacency matrices
# ------------------------------------------------------------

def poisson_matrix(
    n_in: int,
    n_out: int,
    lambda_: float,
    weight: str = "poisson",
    weight_param: float = 1.0,
) -> np.ndarray:
    if n_in < 0 or n_out < 0:
        raise ValueError("Node counts must be nonnegative.")
    if lambda_ < 0:
        raise ValueError("Poisson degree parameter must be nonnegative.")

    degrees = np.minimum(
        np.random.poisson(lambda_, size=n_in),
        n_out,
    )

    A = np.zeros((n_in, n_out), dtype=float)

    for i, k in enumerate(degrees):
        k = int(k)
        if k == 0:
            continue

        targets = np.random.choice(n_out, size=k, replace=False)
        A[i, targets] = _sample_weights(k, weight, weight_param)

    return A


def pareto_matrix(
    n_in: int,
    n_out: int,
    alpha: float,
    weight: str = "poisson",
    weight_param: float = 1.0,
) -> np.ndarray:
    if n_in < 0 or n_out < 0:
        raise ValueError("Node counts must be nonnegative.")
    if alpha <= 0:
        raise ValueError("Pareto degree parameter must be positive.")

    raw = np.random.pareto(alpha, size=n_in) + 1.0
    degrees = np.minimum(
        np.maximum(np.round(raw), 1).astype(int),
        n_out,
    )

    A = np.zeros((n_in, n_out), dtype=float)

    for i, k in enumerate(degrees):
        k = int(k)
        if k == 0:
            continue

        targets = np.random.choice(n_out, size=k, replace=False)
        A[i, targets] = _sample_weights(k, weight, weight_param)

    return A


# ------------------------------------------------------------
# Random bipartite network (no degree or weight distribution)
# ------------------------------------------------------------

def random_bipartite(n_humans: int, n_mosquitoes: int, p: float, rng=None) -> Network:
    """Directed random bipartite network: every human->mosquito and every mosquito->human
    pair is an edge independently with probability p (Bernoulli per pair), all weights 1.
    No human->human or mosquito->mosquito edges. Mean out-degree is p * n_mosquitoes for
    humans and p * n_humans for mosquitoes.

    rng: seed or Generator; None uses the module's global RNG (seeded from config.json at
    import), so it is reproducible only if that global state is.
    """
    if n_humans < 0 or n_mosquitoes < 0:
        raise ValueError("Node counts must be nonnegative.")
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1].")
    draw = np.random.random if rng is None else np.random.default_rng(rng).random
    n = n_humans + n_mosquitoes
    A = np.zeros((n, n))
    A[:n_humans, n_humans:] = draw((n_humans, n_mosquitoes)) < p
    A[n_humans:, :n_humans] = draw((n_mosquitoes, n_humans)) < p
    return Network(n_humans, n_mosquitoes, matrix=A)


# ------------------------------------------------------------
# Weekly case counts on a next-generation matrix
# ------------------------------------------------------------

def simulate_counts(K: np.ndarray, T: int, nu: float, rng) -> np.ndarray:
    """Weekly case counts per node, shape (T, n).

    K[i, j] = expected cases node i generates in node j one week later;
    nu = expected imported cases per node per week. Stationary iff rho(K) < 1.
    """
    y = np.zeros((T, K.shape[0]))
    y[0] = rng.poisson(nu, K.shape[0])
    for t in range(1, T):
        y[t] = rng.poisson(nu + y[t - 1] @ K)
    return y
