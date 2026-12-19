"""Ordered sequence window construction from connection-level network records."""

from __future__ import annotations

from typing import Literal
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def build_sequences_from_arrays(
    features: np.ndarray,
    labels: np.ndarray,
    seq_len: int = 10,
    stride: int = 1,
    label_mode: Literal["last", "majority"] = "last",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2D tabular network records into 3D fixed-length sequence windows.

    ORDERING ASSUMPTION & SPECIFICATION:
    1. Ordering Rule: Records are assumed to be ordered chronologically by connection
       arrival sequence within the given data partition (or client node).
    2. Windowing: A sliding window of length L captures context from preceding
       connections [r_t, r_{t+1}, ..., r_{t+L-1}].
    3. Label Assignment: Under 'last' mode, the label of the window is the class
       of the final record r_{t+L-1} (representing the incoming event to be classified).
       Under 'majority' mode, the label is the most frequent class in the window.
    4. Incomplete Sequences: Leftover records at the tail of length < L are dropped
       to ensure uniform [B, L, F] tensor shapes without artificial padding.
    5. Boundary Isolation: Sequences must be constructed strictly within isolated
       partitions (client or dataset split). Never run across partition boundaries.

    Args:
        features: 2D array of normalized features with shape [N, F].
        labels: 1D array of integer labels with shape [N].
        seq_len: Sequence window length L (number of connection time steps).
        stride: Window sliding step size S (S=1 for overlapping, S=L for non-overlapping).
        label_mode: 'last' (target of last time-step) or 'majority' (mode in window).

    Returns:
        Tuple of:
            X: 3D float32 array of shape [num_sequences, L, F].
            y: 1D int64 array of shape [num_sequences].

    Raises:
        ValueError: If input dimensions are invalid or seq_len <= 0.
    """
    if features.ndim != 2:
        raise ValueError(
            f"features must be a 2D array of shape [N, F], got shape {features.shape}."
        )
    if labels.ndim != 1:
        raise ValueError(
            f"labels must be a 1D array of shape [N], got shape {labels.shape}."
        )
    if len(features) != len(labels):
        raise ValueError(
            f"Length mismatch: features has {len(features)} rows, labels has {len(labels)}."
        )
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}.")
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}.")

    n_samples, feat_dim = features.shape

    if n_samples < seq_len:
        # Not enough records to form even one complete sequence
        empty_x = np.empty((0, seq_len, feat_dim), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.int64)
        return empty_x, empty_y

    # Calculate number of sequences
    num_sequences = (n_samples - seq_len) // stride + 1

    # Extract sliding windows using sliding_window_view
    # sliding_window_view along axis 0 produces shape [num_all_windows, feat_dim, seq_len]
    windows = sliding_window_view(features, window_shape=seq_len, axis=0)
    # Subsample by stride: shape [num_sequences, feat_dim, seq_len]
    subsampled = windows[::stride][:num_sequences]
    # Transpose to canonical [num_sequences, seq_len, feat_dim]
    x_sequences = np.ascontiguousarray(
        subsampled.transpose(0, 2, 1), dtype=np.float32
    )

    # Label extraction
    if label_mode == "last":
        # Label of the final record in the window: index i + seq_len - 1
        y_sequences = np.ascontiguousarray(
            labels[seq_len - 1 :: stride][:num_sequences], dtype=np.int64
        )
    elif label_mode == "majority":
        label_windows = sliding_window_view(labels, window_shape=seq_len)[::stride][:num_sequences]
        # Fast mode computation along rows
        modes = np.array(
            [np.bincount(window).argmax() for window in label_windows],
            dtype=np.int64,
        )
        y_sequences = np.ascontiguousarray(modes, dtype=np.int64)
    else:
        raise ValueError(
            f"Unsupported label_mode '{label_mode}'. Choose 'last' or 'majority'."
        )

    return x_sequences, y_sequences


def build_client_sequences(
    client_records: dict[str, tuple[np.ndarray, np.ndarray]],
    seq_len: int = 10,
    stride: int = 1,
    label_mode: Literal["last", "majority"] = "last",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build sequence windows independently per client partition.

    Guarantees that sequences NEVER cross client boundaries.

    Args:
        client_records: Dictionary mapping client_id to (features, labels).
        seq_len: Sequence window length L.
        stride: Window stride step.
        label_mode: 'last' or 'majority'.

    Returns:
        Dictionary mapping client_id to (X_seq, y_seq).
    """
    client_sequences: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for client_id, (feats, lbls) in client_records.items():
        x_seq, y_seq = build_sequences_from_arrays(
            features=feats,
            labels=lbls,
            seq_len=seq_len,
            stride=stride,
            label_mode=label_mode,
        )
        client_sequences[client_id] = (x_seq, y_seq)

    return client_sequences


class SequenceBuilder:
    """Configurable sequence builder transforming tabular NSL-KDD records into sequences."""

    def __init__(
        self,
        sequence_length: int = 10,
        stride: int = 1,
        label_mode: Literal["last", "majority"] = "last",
    ) -> None:
        self.seq_len = sequence_length
        self.stride = stride
        self.label_mode = label_mode

    def build(
        self,
        features: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build sequences from single partition arrays."""
        return build_sequences_from_arrays(
            features=features,
            labels=labels,
            seq_len=self.seq_len,
            stride=self.stride,
            label_mode=self.label_mode,
        )

    def build_clients(
        self,
        client_records: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Build sequences for multiple isolated client partitions."""
        return build_client_sequences(
            client_records=client_records,
            seq_len=self.seq_len,
            stride=self.stride,
            label_mode=self.label_mode,
        )


def build_grouped_unsw_sequences(
    features: np.ndarray,
    labels: np.ndarray,
    proto: np.ndarray,
    service: np.ndarray,
    seq_len: int = 10,
    stride: int = 1,
    label_mode: Literal["last", "majority", "mode"] = "mode",
) -> tuple[np.ndarray, np.ndarray]:
    """Construct sequences within (proto, service) session boundaries for UNSW-NB15.

    1. Records are grouped by (proto, service) tuples.
    2. Original arrival ordering is strictly preserved within each group.
    3. Windows of length seq_len are constructed with stride.
    4. If label_mode in ('mode', 'majority'), window label is the majority class.
       If label_mode == 'last', window label is the final record.
    5. Sequences never cross (proto, service) session boundaries.
    """
    import pandas as pd

    mode = "majority" if label_mode in ("majority", "mode") else "last"
    keys = [f"{p}_{s}" for p, s in zip(proto, service)]
    df_idx = pd.DataFrame({"key": keys, "idx": np.arange(len(labels))})

    seq_x_list: list[np.ndarray] = []
    seq_y_list: list[np.ndarray] = []

    for _, group in df_idx.groupby("key", sort=False):
        grp_len = len(group)
        if grp_len >= seq_len:
            grp_indices = group["idx"].values
            gx = features[grp_indices]
            gy = labels[grp_indices]
            sx, sy = build_sequences_from_arrays(
                features=gx,
                labels=gy,
                seq_len=seq_len,
                stride=stride,
                label_mode=mode,
            )
            if len(sy) > 0:
                seq_x_list.append(sx)
                seq_y_list.append(sy)

    if len(seq_x_list) == 0:
        return (
            np.empty((0, seq_len, features.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return np.concatenate(seq_x_list, axis=0), np.concatenate(seq_y_list, axis=0)


def oversample_local_client_sequences(
    seq_x: np.ndarray,
    seq_y: np.ndarray,
    oversampling_ratio: float = 0.25,
    max_samples_per_class: int = 1500,
    num_classes: int = 10,
    class_names: dict[int, str] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Controlled minority oversampling strictly inside local client training sequences.

    For each class present in the client:
        target_count = min(int(max_class_count * oversampling_ratio), max_samples_per_class)
        If current_count < target_count:
            Keep all original samples
            Sample (target_count - current_count) with replacement
            Concatenate
    Classes absent in this client remain absent (0 samples).
    Never downsamples majority classes.

    Returns:
        new_x: Oversampled feature sequences
        new_y: Oversampled label sequence array
        stats: Dictionary of per-class before/after counts and multipliers
    """
    rng = np.random.default_rng(seed)
    unique_classes, orig_counts = np.unique(seq_y, return_counts=True)
    count_dict = dict(zip(unique_classes, orig_counts))
    max_class_count = max(orig_counts) if len(orig_counts) > 0 else 0

    new_x_list: list[np.ndarray] = []
    new_y_list: list[np.ndarray] = []
    stats: dict[str, dict[str, int | float]] = {}

    for c in range(num_classes):
        c_label = class_names.get(c, str(c)) if class_names else str(c)
        orig_c = int(count_dict.get(c, 0))
        if orig_c == 0:
            stats[c_label] = {"before": 0, "after": 0, "multiplier": 0.0}
            continue

        c_indices = np.where(seq_y == c)[0]
        # Calculate target count
        target_c = min(int(max_class_count * oversampling_ratio), max_samples_per_class)
        target_c = max(orig_c, target_c)  # Never reduce existing samples

        # Keep all original samples
        selected_indices = list(c_indices)

        # Oversample minority if needed
        needed = target_c - orig_c
        if needed > 0:
            oversampled_idx = rng.choice(c_indices, size=needed, replace=True)
            selected_indices.extend(oversampled_idx)

        new_x_list.append(seq_x[selected_indices])
        new_y_list.append(seq_y[selected_indices])

        mult = len(selected_indices) / orig_c
        stats[c_label] = {
            "before": orig_c,
            "after": len(selected_indices),
            "multiplier": round(float(mult), 2),
        }

    new_x = np.concatenate(new_x_list, axis=0)
    new_y = np.concatenate(new_y_list, axis=0)

    # Shuffle training sequences so mini-batches are well-mixed
    perm = rng.permutation(len(new_y))
    new_x = new_x[perm]
    new_y = new_y[perm]

    return new_x, new_y, stats

