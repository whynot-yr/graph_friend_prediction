"""Evaluation helpers for AUC, ROC curves, and Precision@L."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC for binary labels and continuous scores."""
    return float(roc_auc_score(y_true, scores))


def compute_roc_dataframe(
    y_true: np.ndarray, method_scores: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Create a long-form ROC curve table for multiple methods."""
    rows: list[dict[str, float | str]] = []
    for method, scores in method_scores.items():
        fpr, tpr, thresholds = roc_curve(y_true, scores)
        for f, t, threshold in zip(fpr, tpr, thresholds):
            rows.append(
                {
                    "method": method,
                    "fpr": float(f),
                    "tpr": float(t),
                    "threshold": float(threshold),
                }
            )
    return pd.DataFrame(rows)


def precision_at_l(
    candidates: list[tuple[int, int]],
    scores: np.ndarray,
    test_pos_edges_set: set[tuple[int, int]],
    l_value: int,
) -> float:
    """Compute course-style Precision@L from a global ranked candidate list."""
    if l_value <= 0 or len(candidates) == 0:
        return 0.0
    top_k = min(l_value, len(candidates))
    order = np.argsort(-scores, kind="mergesort")[:top_k]
    hits = sum(1 for idx in order if candidates[int(idx)] in test_pos_edges_set)
    return float(hits / top_k)
