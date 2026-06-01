"""Main entry point for basic social network link prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import build_sparse_adjacency, load_edges
from evaluation import compute_auc, compute_roc_dataframe, precision_at_l
from graph_features import FEATURE_NAMES, check_feature_matrix, extract_features
from split_utils import make_repeated_splits, sample_negative_edges
from visualization import (
    plot_auc_bar,
    plot_lr_weights,
    plot_network,
    plot_precision_at_l,
    plot_roc_curves,
)

METHODS = ["CN", "JC", "AA", "RA", "PA", "LogisticRegression"]
L_VALUES = [10, 20, 50, 100, 200, 500]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Basic Link Prediction project.")
    parser.add_argument("--data_path", default="data/faux_magnolia_edges.csv")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_nodes", type=int, default=1461)
    parser.add_argument("--top_L", type=int, default=20)
    return parser.parse_args()


def normalize_edges(edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return edges normalized as sorted undirected pairs."""
    return [(min(u, v), max(u, v)) for u, v in edges if u != v]


def make_candidate_edges(
    n_nodes: int,
    context_edges: list[tuple[int, int]],
    ml_train_pos_edges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Build global candidates ``U - context_edges - ml_train_pos_edges``."""
    excluded = set(context_edges) | set(ml_train_pos_edges)
    return [
        (u, v)
        for u in range(n_nodes)
        for v in range(u + 1, n_nodes)
        if (u, v) not in excluded
    ]


def build_recommendation_matrix(
    n_nodes: int,
    top_l: int,
    context_edges: list[tuple[int, int]],
    ml_train_pos_edges: list[tuple[int, int]],
    A_context,
    model: Pipeline,
) -> np.ndarray:
    """Build per-node top-L recommendation matrix using Logistic Regression."""
    matrix = np.full((n_nodes, top_l), -1, dtype=int)
    candidates = make_candidate_edges(n_nodes, context_edges, ml_train_pos_edges)
    X_candidates, _ = extract_features(candidates, A_context)
    check_feature_matrix(X_candidates, FEATURE_NAMES)
    scores = model.predict_proba(X_candidates)[:, 1]

    per_node: list[list[tuple[float, int]]] = [[] for _ in range(n_nodes)]
    for (u, v), score in zip(candidates, scores):
        score_value = float(score)
        per_node[u].append((score_value, v))
        per_node[v].append((score_value, u))

    for u, scored_nodes in enumerate(per_node):
        if not scored_nodes:
            continue
        scored_nodes.sort(key=lambda item: (-item[0], item[1]))
        top_nodes = [node for _, node in scored_nodes[:top_l]]
        matrix[u, : len(top_nodes)] = top_nodes
    return matrix


def save_recommendation_matrix(matrix: np.ndarray, output_path: Path) -> None:
    """Save recommendation matrix with columns node, rank_1, ..., rank_L."""
    columns = ["node"] + [f"rank_{i + 1}" for i in range(matrix.shape[1])]
    rows = np.column_stack([np.arange(matrix.shape[0]), matrix])
    pd.DataFrame(rows, columns=columns).to_csv(output_path, index=False)


def run_split(
    split_id: int,
    split: dict[str, list[tuple[int, int]]],
    full_edges_set: set[tuple[int, int]],
    n_nodes: int,
    seed: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], Pipeline, object]:
    """Run one repeated random split and save per-split metrics and ROC data."""
    context_edges = normalize_edges(split["context_edges"])
    ml_train_pos_edges = normalize_edges(split["ml_train_pos_edges"])
    test_pos_edges = normalize_edges(split["test_pos_edges"])

    print(
        f"Split {split_id}: |context_edges|={len(context_edges)}, "
        f"|ml_train_pos_edges|={len(ml_train_pos_edges)}, |test_pos_edges|={len(test_pos_edges)}"
    )
    if set(context_edges) & set(ml_train_pos_edges):
        raise AssertionError("context_edges and ml_train_pos_edges overlap.")
    if set(context_edges) & set(test_pos_edges):
        raise AssertionError("context_edges and test_pos_edges overlap.")
    if set(ml_train_pos_edges) & set(test_pos_edges):
        raise AssertionError("ml_train_pos_edges and test_pos_edges overlap.")

    A_context = build_sparse_adjacency(context_edges, n_nodes)
    for u, v in test_pos_edges:
        if A_context[u, v] != 0:
            raise AssertionError("A_context contains a hidden test edge.")

    ml_train_neg_edges = sample_negative_edges(
        n_nodes=n_nodes,
        full_edges_set=full_edges_set,
        num_samples=len(ml_train_pos_edges),
        seed=seed + split_id + 1000,
    )
    test_neg_edges = sample_negative_edges(
        n_nodes=n_nodes,
        full_edges_set=full_edges_set,
        num_samples=len(test_pos_edges),
        seed=seed + split_id + 2000,
    )
    for edge in ml_train_neg_edges + test_neg_edges:
        if edge in full_edges_set:
            raise AssertionError("Negative sampling produced a true edge.")

    train_edges = ml_train_pos_edges + ml_train_neg_edges
    y_train = np.array([1] * len(ml_train_pos_edges) + [0] * len(ml_train_neg_edges))
    X_train, feature_names = extract_features(train_edges, A_context)
    check_feature_matrix(X_train, feature_names)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)),
        ]
    )
    if not isinstance(model.named_steps["scaler"], StandardScaler):
        raise AssertionError("Logistic Regression pipeline must use StandardScaler.")
    model.fit(X_train, y_train)

    test_edges = test_pos_edges + test_neg_edges
    y_test = np.array([1] * len(test_pos_edges) + [0] * len(test_neg_edges))
    X_test, _ = extract_features(test_edges, A_context)
    check_feature_matrix(X_test, feature_names)

    method_scores: dict[str, np.ndarray] = {
        "CN": X_test[:, 0],
        "JC": X_test[:, 1],
        "AA": X_test[:, 2],
        "RA": X_test[:, 3],
        "PA": X_test[:, 4],
        "LogisticRegression": model.predict_proba(X_test)[:, 1],
    }

    candidates = make_candidate_edges(n_nodes, context_edges, ml_train_pos_edges)
    X_candidates, _ = extract_features(candidates, A_context)
    check_feature_matrix(X_candidates, feature_names)
    candidate_scores: dict[str, np.ndarray] = {
        "CN": X_candidates[:, 0],
        "JC": X_candidates[:, 1],
        "AA": X_candidates[:, 2],
        "RA": X_candidates[:, 3],
        "PA": X_candidates[:, 4],
        "LogisticRegression": model.predict_proba(X_candidates)[:, 1],
    }

    test_pos_edges_set = set(test_pos_edges)
    metric_rows: list[dict[str, float | str]] = []
    for method in METHODS:
        row: dict[str, float | str] = {
            "method": method,
            "AUC": compute_auc(y_test, method_scores[method]),
        }
        for l_value in L_VALUES:
            row[f"Precision@{l_value}"] = precision_at_l(
                candidates, candidate_scores[method], test_pos_edges_set, l_value
            )
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    roc_df = compute_roc_dataframe(y_test, method_scores)
    metrics_df.to_csv(output_dir / "metrics" / f"split_{split_id}_metrics.csv", index=False)
    roc_df.to_csv(output_dir / "metrics" / f"split_{split_id}_roc.csv", index=False)

    lr_weights = {
        "split_id": split_id,
        **dict(zip(feature_names, model.named_steps["clf"].coef_[0])),
    }
    print("  Precision@L uses global candidates, not Average Precision.")
    return metrics_df, roc_df, lr_weights, model, A_context


def summarize_metrics(split_metrics: list[pd.DataFrame]) -> pd.DataFrame:
    """Aggregate per-split metrics into mean and standard deviation columns."""
    combined = pd.concat(split_metrics, ignore_index=True)
    rows: list[dict[str, float | str]] = []
    for method in METHODS:
        group = combined[combined["method"] == method]
        row: dict[str, float | str] = {"method": method}
        for metric in ["AUC"] + [f"Precision@{l}" for l in L_VALUES]:
            values = group[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    """Run the complete basic link prediction experiment."""
    args = parse_args()
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"
    recommendations_dir = output_dir / "recommendations"
    for directory in [metrics_dir, figures_dir, recommendations_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    edges = load_edges(args.data_path, args.n_nodes)
    full_edges_set = set(edges)
    print("Dataset loaded:")
    print(f"N = {args.n_nodes}")
    print(f"Edges = {len(edges)}")
    print()
    print(f"Repeated splits = {args.n_splits}")
    print()
    print("Methods:")
    print(", ".join(METHODS))
    print()

    splits = make_repeated_splits(edges, args.n_splits, args.seed)
    split_metrics: list[pd.DataFrame] = []
    split0_roc: pd.DataFrame | None = None
    split0_metrics: pd.DataFrame | None = None
    lr_weight_rows: list[dict[str, float]] = []
    last_model: Pipeline | None = None
    last_A_context = None
    last_split = None

    for split_id, split in enumerate(splits):
        metrics_df, roc_df, lr_weights, model, A_context = run_split(
            split_id, split, full_edges_set, args.n_nodes, args.seed, output_dir
        )
        split_metrics.append(metrics_df)
        lr_weight_rows.append(lr_weights)
        last_model = model
        last_A_context = A_context
        last_split = split
        if split_id == 0:
            split0_roc = roc_df
            split0_metrics = metrics_df

    summary_df = summarize_metrics(split_metrics)
    summary_df.to_csv(metrics_dir / "summary_metrics.csv", index=False)
    lr_weights_df = pd.DataFrame(lr_weight_rows)
    lr_weights_df.to_csv(metrics_dir / "lr_weights.csv", index=False)

    if last_model is None or last_A_context is None or last_split is None:
        raise RuntimeError("No split was executed.")
    recommendation_matrix = build_recommendation_matrix(
        args.n_nodes,
        args.top_L,
        normalize_edges(last_split["context_edges"]),
        normalize_edges(last_split["ml_train_pos_edges"]),
        last_A_context,
        last_model,
    )
    save_recommendation_matrix(
        recommendation_matrix, recommendations_dir / "recommendation_matrix.csv"
    )

    plot_network(
        normalize_edges(last_split["context_edges"]),
        args.n_nodes,
        str(figures_dir / "network_visualization.png"),
        "context_edges from last split",
    )
    plot_auc_bar(summary_df, str(figures_dir / "auc_bar.png"))
    plot_precision_at_l(summary_df, str(figures_dir / "precision_at_L.png"))
    if split0_roc is not None and split0_metrics is not None:
        plot_roc_curves(split0_roc, split0_metrics, str(figures_dir / "roc_curves_split0.png"))
    plot_lr_weights(lr_weights_df, str(figures_dir / "lr_weights.png"))

    print()
    print("Final average metrics:")
    display_cols = ["method", "AUC_mean", "AUC_std", "Precision@10_mean", "Precision@100_mean"]
    print(summary_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print()
    print("Output files saved to:")
    print(metrics_dir / "summary_metrics.csv")
    print(recommendations_dir / "recommendation_matrix.csv")
    print(figures_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
