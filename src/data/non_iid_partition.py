"""Non-IID data partitioning for federated learning nodes."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from src.data.config import CLASS_NAMES


def partition_non_iid(
    features: np.ndarray,
    labels: np.ndarray,
    num_clients: int = 5,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 10,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Partition tabular connection data into Non-IID client subsets using Dirichlet distribution.

    ALGORITHM:
    1. For each class c in [0..num_classes - 1]:
       - Identify all sample indices where label == c.
       - Sample client proportions p ~ Dirichlet(alpha * 1_K) where K = num_clients.
       - Distribute the indices among the K clients according to p.
    2. Maintain temporal ordering: Indices allocated to each client are sorted
       chronologically to preserve sequential consistency for sequence building.
    3. Small alpha (e.g. 0.1, 0.5) induces strong Non-IID skew; large alpha (e.g. 100)
       approaches an IID distribution.

    Args:
        features: 2D array of normalized features [N, F].
        labels: 1D array of integer labels [N] with classes in [0..num_classes-1].
        num_clients: Number of simulated federated clients (K).
        alpha: Dirichlet concentration parameter (lower = more heterogeneous).
        seed: Random seed for 100% reproducible partitioning.
        min_samples_per_client: Minimum required sample count per client node.

    Returns:
        Dictionary mapping 'client_1', 'client_2', ... to (features_k, labels_k).

    Raises:
        ValueError: If num_clients <= 0 or alpha <= 0 or sample size is insufficient.
    """
    if num_clients <= 0:
        raise ValueError(f"num_clients must be > 0, got {num_clients}.")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}.")
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same length.")

    total_samples = len(labels)
    if total_samples < num_clients * min_samples_per_client:
        raise ValueError(
            f"Total samples ({total_samples}) is insufficient for {num_clients} "
            f"clients requiring at least {min_samples_per_client} samples each."
        )

    rng = np.random.default_rng(seed)
    unique_classes = np.unique(labels)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    # Distribute indices per class via Dirichlet allocation
    for c in unique_classes:
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        n_c = len(idx_c)

        if n_c == 0:
            continue

        # Sample Dirichlet proportions
        proportions = rng.dirichlet(np.full(num_clients, alpha))

        # Determine split points
        counts = (proportions * n_c).astype(int)
        # Allocate any remainder to the client with largest fractional part
        remainder = n_c - counts.sum()
        if remainder > 0:
            fractions = (proportions * n_c) - counts
            top_clients = np.argsort(-fractions)[:remainder]
            for c_idx in top_clients:
                counts[c_idx] += 1

        # Slice and assign
        start = 0
        for k in range(num_clients):
            end = start + counts[k]
            if end > start:
                client_indices[k].extend(idx_c[start:end])
            start = end

    # Package client records
    client_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k in range(num_clients):
        # Sort indices to preserve connection arrival order
        k_indices = np.array(sorted(client_indices[k]), dtype=np.int64)

        if len(k_indices) < min_samples_per_client:
            # If Dirichlet yielded too few samples for client k, borrow from largest client
            largest_client = int(np.argmax([len(idx) for idx in client_indices]))
            deficit = min_samples_per_client - len(k_indices)
            stolen = client_indices[largest_client][-deficit:]
            client_indices[largest_client] = client_indices[largest_client][:-deficit]
            k_indices = np.array(sorted(list(k_indices) + stolen), dtype=np.int64)

        client_id = f"client_{k + 1}"
        client_data[client_id] = (
            features[k_indices],
            labels[k_indices],
        )

    return client_data


def compute_client_class_distribution(
    client_data: dict[str, tuple[np.ndarray, np.ndarray]],
    num_classes: int = 5,
) -> pd.DataFrame:
    """Compute measurable per-client class counts and percentage distributions.

    Args:
        client_data: Dictionary mapping client_id to (features, labels).
        num_classes: Number of distinct classes (default 5 for NSL-KDD).

    Returns:
        pandas DataFrame detailing class counts, totals, and percentages per client.
    """
    rows = []
    for client_id, (_, lbls) in client_data.items():
        total = len(lbls)
        row: dict[str, Any] = {"client_id": client_id, "total_samples": total}

        for c in range(num_classes):
            c_name = CLASS_NAMES.get(c, f"Class_{c}")
            count = int((lbls == c).sum())
            pct = (count / total * 100.0) if total > 0 else 0.0
            row[f"{c_name}_count"] = count
            row[f"{c_name}_pct"] = round(pct, 2)

        rows.append(row)

    df_summary = pd.DataFrame(rows)
    return df_summary


class NonIIDPartitioner:
    """Convenience wrapper for non-IID partitioning and distribution reporting."""

    def __init__(
        self,
        num_clients: int = 5,
        alpha: float = 0.5,
        seed: int = 42,
        min_samples_per_client: int = 10,
    ) -> None:
        self.num_clients = num_clients
        self.alpha = alpha
        self.seed = seed
        self.min_samples_per_client = min_samples_per_client

    def partition(
        self,
        features: np.ndarray,
        labels: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Partition features and labels into non-IID client subsets."""
        return partition_non_iid(
            features=features,
            labels=labels,
            num_clients=self.num_clients,
            alpha=self.alpha,
            seed=self.seed,
            min_samples_per_client=self.min_samples_per_client,
        )

    def get_distribution(
        self,
        client_data: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:
        """Compute summary DataFrame of client class distributions."""
        return compute_client_class_distribution(client_data)
