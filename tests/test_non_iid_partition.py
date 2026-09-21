"""Unit tests for non_iid_partition.py."""

import numpy as np
import pytest

from src.data.non_iid_partition import (
    NonIIDPartitioner,
    compute_client_class_distribution,
    partition_non_iid,
)


@pytest.fixture
def synthetic_labeled_data():
    """Create synthetic dataset with skewed class frequencies resembling NSL-KDD."""
    rng = np.random.default_rng(123)
    n_samples = 1000
    feat_dim = 10

    # 50% Normal (0), 30% DoS (1), 15% Probe (2), 4% R2L (3), 1% U2R (4)
    probs = [0.50, 0.30, 0.15, 0.04, 0.01]
    labels = rng.choice(5, size=n_samples, p=probs).astype(np.int64)
    features = rng.standard_normal((n_samples, feat_dim)).astype(np.float32)
    return features, labels


def test_partition_client_count(synthetic_labeled_data):
    """Verify correct number of clients and naming scheme."""
    features, labels = synthetic_labeled_data
    num_clients = 4
    partitions = partition_non_iid(features, labels, num_clients=num_clients, seed=42)

    assert len(partitions) == num_clients
    for i in range(1, num_clients + 1):
        assert f"client_{i}" in partitions


def test_partition_total_samples_conserved(synthetic_labeled_data):
    """Verify all samples are allocated without omission or duplication."""
    features, labels = synthetic_labeled_data
    partitions = partition_non_iid(features, labels, num_clients=5, seed=42)

    total_allocated = sum(len(lbls) for _, lbls in partitions.values())
    assert total_allocated == len(labels)


def test_partition_reproducibility(synthetic_labeled_data):
    """Verify partitioner is strictly deterministic given the same seed."""
    features, labels = synthetic_labeled_data
    part_a = partition_non_iid(features, labels, num_clients=3, alpha=0.5, seed=99)
    part_b = partition_non_iid(features, labels, num_clients=3, alpha=0.5, seed=99)

    for client_id in part_a:
        np.testing.assert_array_equal(part_a[client_id][0], part_b[client_id][0])
        np.testing.assert_array_equal(part_a[client_id][1], part_b[client_id][1])


def test_partition_different_seeds(synthetic_labeled_data):
    """Verify different seeds produce different client allocations."""
    features, labels = synthetic_labeled_data
    part_a = partition_non_iid(features, labels, num_clients=3, alpha=0.5, seed=1)
    part_b = partition_non_iid(features, labels, num_clients=3, alpha=0.5, seed=2)

    # Different seeds should yield different distributions for client_1
    assert not np.array_equal(part_a["client_1"][1], part_b["client_1"][1])


def test_partition_non_iid_skew(synthetic_labeled_data):
    """Verify small alpha produces measurable differences in class distributions across clients."""
    features, labels = synthetic_labeled_data
    # Low alpha (0.1) induces strong skew
    partitions = partition_non_iid(features, labels, num_clients=3, alpha=0.1, seed=42)
    dist_df = compute_client_class_distribution(partitions, num_classes=5)

    assert len(dist_df) == 3
    assert "Normal_pct" in dist_df.columns
    assert "DoS_pct" in dist_df.columns

    # Normal percentages across the 3 clients should vary significantly
    normal_pcts = dist_df["Normal_pct"].values
    std_dev = np.std(normal_pcts)
    assert std_dev > 5.0, f"Expected significant Non-IID skew, got std={std_dev}"


def test_compute_client_class_distribution(synthetic_labeled_data):
    """Verify summary table formatting and percentage calculations."""
    features, labels = synthetic_labeled_data
    partitions = partition_non_iid(features, labels, num_clients=3, seed=42)
    summary = compute_client_class_distribution(partitions)

    assert "client_id" in summary.columns
    assert "total_samples" in summary.columns
    for c_name in ["Normal", "DoS", "Probe", "R2L", "U2R"]:
        assert f"{c_name}_count" in summary.columns
        assert f"{c_name}_pct" in summary.columns

    for _, row in summary.iterrows():
        total = row["total_samples"]
        counts_sum = sum(row[f"{c}_count"] for c in ["Normal", "DoS", "Probe", "R2L", "U2R"])
        assert counts_sum == total


def test_partition_invalid_args(synthetic_labeled_data):
    """Verify argument validation for num_clients and alpha."""
    features, labels = synthetic_labeled_data
    with pytest.raises(ValueError, match="num_clients"):
        partition_non_iid(features, labels, num_clients=0)
    with pytest.raises(ValueError, match="alpha"):
        partition_non_iid(features, labels, alpha=-0.5)
