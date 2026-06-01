"""Repeated random split and negative sampling utilities."""

from __future__ import annotations

import random


def make_repeated_splits(
    edges: list[tuple[int, int]], n_splits: int, seed: int
) -> list[dict[str, list[tuple[int, int]]]]:
    """Create repeated random train/context/test splits without overlap.

    Each split first sends 80% of full edges to ``outer_train_edges`` and 20%
    to ``test_pos_edges``. The outer train edges are then split into 80%
    ``context_edges`` and 20% ``ml_train_pos_edges``.
    """
    if n_splits <= 0:
        raise ValueError("n_splits must be positive.")
    if len(edges) < 5:
        raise ValueError("At least 5 edges are required for the requested split protocol.")

    splits: list[dict[str, list[tuple[int, int]]]] = []
    for split_id in range(n_splits):
        rng = random.Random(seed + split_id)
        shuffled = list(edges)
        rng.shuffle(shuffled)

        outer_cut = int(0.8 * len(shuffled))
        outer_train_edges = shuffled[:outer_cut]
        test_pos_edges = shuffled[outer_cut:]

        context_cut = int(0.8 * len(outer_train_edges))
        context_edges = outer_train_edges[:context_cut]
        ml_train_pos_edges = outer_train_edges[context_cut:]

        context_set = set(context_edges)
        ml_set = set(ml_train_pos_edges)
        test_set = set(test_pos_edges)
        if context_set & ml_set or context_set & test_set or ml_set & test_set:
            raise AssertionError("Split edge sets must be pairwise disjoint.")

        splits.append(
            {
                "context_edges": context_edges,
                "ml_train_pos_edges": ml_train_pos_edges,
                "test_pos_edges": test_pos_edges,
            }
        )
    return splits


def all_possible_edges(n_nodes: int) -> list[tuple[int, int]]:
    """Return all undirected node pairs ``(u, v)`` with ``0 <= u < v < n_nodes``."""
    if n_nodes <= 1:
        return []
    return [(u, v) for u in range(n_nodes) for v in range(u + 1, n_nodes)]


def sample_negative_edges(
    n_nodes: int, full_edges_set: set[tuple[int, int]], num_samples: int, seed: int
) -> list[tuple[int, int]]:
    """Sample non-edges uniformly from ``U - E_full`` without replacement."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative.")

    candidates = [
        (u, v)
        for u in range(n_nodes)
        for v in range(u + 1, n_nodes)
        if (u, v) not in full_edges_set
    ]
    if num_samples > len(candidates):
        raise ValueError(
            f"Requested {num_samples} negative samples, but only {len(candidates)} are available."
        )

    rng = random.Random(seed)
    return rng.sample(candidates, num_samples)
