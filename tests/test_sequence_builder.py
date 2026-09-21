"""Unit tests for sequence_builder.py."""

import numpy as np
import pytest

from src.data.sequence_builder import (
    SequenceBuilder,
    build_client_sequences,
    build_sequences_from_arrays,
)


def test_sequence_shape():
    """Verify sequence array shape is exactly [num_sequences, seq_len, feat_dim]."""
    n_samples, feat_dim = 100, 41
    seq_len, stride = 10, 1

    features = np.random.randn(n_samples, feat_dim).astype(np.float32)
    labels = np.random.randint(0, 5, size=(n_samples,)).astype(np.int64)

    X, y = build_sequences_from_arrays(features, labels, seq_len=seq_len, stride=stride)

    expected_num_seq = (n_samples - seq_len) // stride + 1  # (100 - 10) + 1 = 91
    assert X.shape == (expected_num_seq, seq_len, feat_dim)
    assert y.shape == (expected_num_seq,)
    assert X.dtype == np.float32
    assert y.dtype == np.int64


def test_sequence_content_and_last_label():
    """Verify window content ordering and final-record label assignment."""
    n_samples = 20
    feat_dim = 4
    seq_len = 5
    stride = 1

    # Create distinct identifiable features: row i has all entries = i
    features = np.zeros((n_samples, feat_dim), dtype=np.float32)
    for i in range(n_samples):
        features[i, :] = float(i)
    labels = np.arange(n_samples, dtype=np.int64) % 5

    X, y = build_sequences_from_arrays(
        features, labels, seq_len=seq_len, stride=stride, label_mode="last"
    )

    # First sequence should be rows 0 to 4
    np.testing.assert_array_equal(X[0, 0, :], np.full(feat_dim, 0.0))
    np.testing.assert_array_equal(X[0, -1, :], np.full(feat_dim, 4.0))
    # Label should be label of row 4
    assert y[0] == labels[4]

    # Second sequence should be rows 1 to 5
    np.testing.assert_array_equal(X[1, 0, :], np.full(feat_dim, 1.0))
    np.testing.assert_array_equal(X[1, -1, :], np.full(feat_dim, 5.0))
    assert y[1] == labels[5]


def test_sequence_stride():
    """Verify non-overlapping windows when stride == seq_len."""
    n_samples = 35
    seq_len = 10
    stride = 10

    features = np.ones((n_samples, 8), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    X, y = build_sequences_from_arrays(features, labels, seq_len=seq_len, stride=stride)
    # 35 records with seq_len 10 and stride 10 -> 3 complete sequences (leftover 5 dropped)
    assert X.shape == (3, 10, 8)
    assert y.shape == (3,)


def test_sequence_insufficient_records():
    """Verify graceful handling when total records < seq_len."""
    features = np.zeros((5, 10), dtype=np.float32)
    labels = np.zeros(5, dtype=np.int64)

    X, y = build_sequences_from_arrays(features, labels, seq_len=10)
    assert X.shape == (0, 10, 10)
    assert y.shape == (0,)


def test_sequence_invalid_inputs():
    """Verify input validation and error handling."""
    features = np.zeros((10, 5), dtype=np.float32)
    labels = np.zeros(10, dtype=np.int64)

    # Wrong dimensions
    with pytest.raises(ValueError, match="2D array"):
        build_sequences_from_arrays(np.zeros((10, 5, 2)), labels)
    with pytest.raises(ValueError, match="1D array"):
        build_sequences_from_arrays(features, np.zeros((10, 2)))

    # Length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        build_sequences_from_arrays(features, labels[:5])

    # Non-positive parameters
    with pytest.raises(ValueError, match="seq_len must be > 0"):
        build_sequences_from_arrays(features, labels, seq_len=0)
    with pytest.raises(ValueError, match="stride must be > 0"):
        build_sequences_from_arrays(features, labels, stride=-1)


def test_build_client_sequences_boundary_isolation():
    """Verify sequences never cross boundaries between different clients."""
    # Client 1 has 15 records tagged with 1.0
    c1_feats = np.full((15, 6), 1.0, dtype=np.float32)
    c1_labels = np.zeros(15, dtype=np.int64)

    # Client 2 has 20 records tagged with 2.0
    c2_feats = np.full((20, 6), 2.0, dtype=np.float32)
    c2_labels = np.ones(20, dtype=np.int64)

    client_data = {"c1": (c1_feats, c1_labels), "c2": (c2_feats, c2_labels)}
    client_seqs = build_client_sequences(client_data, seq_len=5, stride=1)

    assert "c1" in client_seqs and "c2" in client_seqs

    X_c1, y_c1 = client_seqs["c1"]
    X_c2, y_c2 = client_seqs["c2"]

    assert X_c1.shape == (11, 5, 6)
    assert X_c2.shape == (16, 5, 6)

    # All values in c1 sequences must be strictly 1.0
    assert np.all(X_c1 == 1.0)
    # All values in c2 sequences must be strictly 2.0
    assert np.all(X_c2 == 2.0)


def test_sequence_majority_label_mode():
    """Verify majority voting label assignment."""
    features = np.zeros((10, 2), dtype=np.float32)
    # 3 of class 1, 2 of class 0 in window 0..5 -> majority is 1
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 2, 2], dtype=np.int64)

    X, y = build_sequences_from_arrays(features, labels, seq_len=5, stride=1, label_mode="majority")
    assert y[0] == 1  # window [1, 1, 1, 0, 0] has mode 1
    assert y[1] == 0  # window [1, 1, 0, 0, 0] has mode 0
