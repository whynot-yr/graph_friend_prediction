"""Traditional graph-theoretic link prediction features."""

from __future__ import annotations

import numpy as np
from scipy import sparse

FEATURE_NAMES = ["CN", "JC", "AA", "RA", "PA"]


def get_neighbor_sets(A_context: sparse.csr_matrix) -> list[set[int]]:
    """Return each node's neighbor set from a CSR adjacency matrix."""
    A_csr = A_context.tocsr()
    return [set(A_csr[i].indices.tolist()) for i in range(A_csr.shape[0])]


def extract_features(
    edge_list: list[tuple[int, int]], A_context: sparse.csr_matrix
) -> tuple[np.ndarray, list[str]]:
    """Extract CN, JC, AA, RA, and PA scores for the given edge list.

    All features are computed only from ``A_context``.
    """
    A_csr = A_context.tocsr()
    degrees = np.asarray(A_csr.sum(axis=1)).ravel().astype(float)
    cn_matrix = (A_csr @ A_csr).tocsr()

    aa_weights = np.zeros_like(degrees, dtype=float)
    aa_mask = degrees > 1
    aa_weights[aa_mask] = 1.0 / np.log(degrees[aa_mask])
    aa_matrix = (A_csr @ sparse.diags(aa_weights, format="csr") @ A_csr).tocsr()

    ra_weights = np.zeros_like(degrees, dtype=float)
    ra_mask = degrees > 0
    ra_weights[ra_mask] = 1.0 / degrees[ra_mask]
    ra_matrix = (A_csr @ sparse.diags(ra_weights, format="csr") @ A_csr).tocsr()

    X = np.zeros((len(edge_list), len(FEATURE_NAMES)), dtype=float)
    if not edge_list:
        return X, list(FEATURE_NAMES)

    rows = np.fromiter((edge[0] for edge in edge_list), dtype=int, count=len(edge_list))
    cols = np.fromiter((edge[1] for edge in edge_list), dtype=int, count=len(edge_list))

    cn = np.asarray(cn_matrix[rows, cols]).ravel().astype(float)
    denom = degrees[rows] + degrees[cols] - cn
    jc = np.divide(cn, denom, out=np.zeros_like(cn, dtype=float), where=denom > 0)
    aa = np.asarray(aa_matrix[rows, cols]).ravel().astype(float)
    ra = np.asarray(ra_matrix[rows, cols]).ravel().astype(float)
    pa = degrees[rows] * degrees[cols]
    X[:, 0] = cn
    X[:, 1] = jc
    X[:, 2] = aa
    X[:, 3] = ra
    X[:, 4] = pa

    return X, list(FEATURE_NAMES)


def check_feature_matrix(X: np.ndarray, feature_names: list[str]) -> None:
    """Run sanity checks for finite values, JC range, and non-identical columns."""
    if np.isnan(X).sum() != 0:
        raise AssertionError("Feature matrix contains NaN values.")
    if np.isinf(X).sum() != 0:
        raise AssertionError("Feature matrix contains infinite values.")
    if "JC" in feature_names and X.shape[0] > 0:
        jc = X[:, feature_names.index("JC")]
        if np.any(jc < -1e-12) or np.any(jc > 1.0 + 1e-12):
            raise AssertionError("Jaccard Coefficient values must be in [0, 1].")
    if X.shape[0] > 0 and X.shape[1] > 1:
        identical_pairs = 0
        total_pairs = X.shape[1] * (X.shape[1] - 1) // 2
        for i in range(X.shape[1]):
            for j in range(i + 1, X.shape[1]):
                identical_pairs += int(np.allclose(X[:, i], X[:, j]))
        if identical_pairs == total_pairs:
            raise AssertionError("All heuristic feature columns are identical.")
