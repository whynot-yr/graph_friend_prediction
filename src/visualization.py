"""Visualization functions for graph prediction outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def plot_network(
    edges: list[tuple[int, int]], n_nodes: int, output_path: str, graph_source: str
) -> None:
    """Plot up to 200 nodes from the largest connected component of a graph."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from(edges)

    components = [component for component in nx.connected_components(graph) if component]
    if not components:
        nodes = list(range(min(n_nodes, 200)))
    else:
        largest = max(components, key=len)
        subgraph_for_degree = graph.subgraph(largest)
        nodes = [
            node
            for node, _ in sorted(
                subgraph_for_degree.degree(), key=lambda item: item[1], reverse=True
            )[:200]
        ]

    subgraph = graph.subgraph(nodes).copy()
    degrees = dict(subgraph.degree())
    sizes = [25 + 8 * degrees.get(node, 0) for node in subgraph.nodes()]
    pos = nx.spring_layout(subgraph, seed=42)

    plt.figure(figsize=(10, 8))
    nx.draw_networkx_edges(subgraph, pos, alpha=0.25, width=0.7, edge_color="#9aa3af")
    nx.draw_networkx_nodes(
        subgraph,
        pos,
        node_size=sizes,
        node_color="#4c78a8",
        alpha=0.85,
        linewidths=0.3,
        edgecolors="white",
    )
    plt.title(f"Social Network Visualization\nsource: {graph_source}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_auc_bar(summary_metrics: pd.DataFrame, output_path: str) -> None:
    """Plot mean ROC-AUC with standard deviation error bars."""
    plt.figure(figsize=(9, 5))
    plt.bar(
        summary_metrics["method"],
        summary_metrics["AUC_mean"],
        yerr=summary_metrics["AUC_std"],
        capsize=4,
        color="#59a14f",
        alpha=0.9,
    )
    plt.ylabel("ROC-AUC")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title("ROC-AUC by Method")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_precision_at_l(summary_metrics: pd.DataFrame, output_path: str) -> None:
    """Plot Precision@L mean curves with standard deviation bands."""
    l_values = [10, 20, 50, 100, 200, 500]
    plt.figure(figsize=(9, 5.5))
    for _, row in summary_metrics.iterrows():
        means = np.array([row[f"Precision@{l}_mean"] for l in l_values], dtype=float)
        stds = np.array([row[f"Precision@{l}_std"] for l in l_values], dtype=float)
        plt.plot(l_values, means, marker="o", label=row["method"])
        plt.fill_between(l_values, means - stds, means + stds, alpha=0.12)
    plt.xlabel("L")
    plt.ylabel("Precision@L")
    plt.title("Precision@L")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_roc_curves(
    roc_df: pd.DataFrame, metrics_df: pd.DataFrame, output_path: str
) -> None:
    """Plot split-0 ROC curves for all methods."""
    auc_map = dict(zip(metrics_df["method"], metrics_df["AUC"]))
    plt.figure(figsize=(7, 6))
    for method, group in roc_df.groupby("method"):
        plt.plot(group["fpr"], group["tpr"], label=f"{method} (AUC={auc_map[method]:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Random")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curves (split 0)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_lr_weights(lr_weights_df: pd.DataFrame, output_path: str) -> None:
    """Plot mean standardized Logistic Regression coefficients."""
    feature_names = ["CN", "JC", "AA", "RA", "PA"]
    means = lr_weights_df[feature_names].mean(axis=0)
    stds = lr_weights_df[feature_names].std(axis=0, ddof=1).fillna(0.0)
    plt.figure(figsize=(7, 5))
    plt.bar(feature_names, means, yerr=stds, capsize=4, color="#f28e2b", alpha=0.9)
    plt.axhline(0, color="#555555", linewidth=0.8)
    plt.ylabel("standardized coefficient")
    plt.title("Logistic Regression Weights")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def ensure_figure_dir(output_dir: str) -> Path:
    """Create and return the figures directory."""
    path = Path(output_dir) / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path
