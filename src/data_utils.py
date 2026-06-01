"""Data loading and sparse graph construction utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def load_edges(data_path: str, n_nodes: int) -> list[tuple[int, int]]:
    """Load, validate, undirect, de-duplicate, and sort social network edges.

    Parameters
    ----------
    data_path:
        Path to a CSV file with columns ``V1`` and ``V2``.
    n_nodes:
        Fixed number of nodes. Valid node ids are ``0 <= id < n_nodes``.

    Returns
    -------
    list[tuple[int, int]]
        Sorted list of unique undirected edges ``(u, v)`` with ``u < v``.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(path, usecols=["V1", "V2"])
    edge_set: set[tuple[int, int]] = set()
    for row in df.itertuples(index=False):
        u = int(row.V1)
        v = int(row.V2)
        if not (0 <= u < n_nodes) or not (0 <= v < n_nodes):
            raise ValueError(
                f"Invalid node id in edge ({u}, {v}); expected ids in [0, {n_nodes})."
            )
        if u == v:
            continue
        edge_set.add((min(u, v), max(u, v)))

    return sorted(edge_set)


def build_sparse_adjacency(
    edges: list[tuple[int, int]], n_nodes: int
) -> sparse.csr_matrix:
    """Build an undirected CSR adjacency matrix from an edge list.

    The returned matrix has shape ``(n_nodes, n_nodes)``, zero diagonal, and
    symmetric entries for every input edge.
    """
    if not edges:
        return sparse.csr_matrix((n_nodes, n_nodes), dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    for u, v in edges:
        if u == v:
            continue
        rows.extend([u, v])
        cols.extend([v, u])

    data = np.ones(len(rows), dtype=np.float64)
    adjacency = sparse.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency
