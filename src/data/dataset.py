"""PyTorch Dataset and DataLoader interface for NSL-KDD sequence data in Federated Learning."""

from __future__ import annotations

from typing import Any
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

from src.data.config import DataConfig
from src.data.non_iid_partition import (
    compute_client_class_distribution,
    partition_non_iid,
)
from src.data.preprocessing import (
    NSLDataPreprocessor,
    generate_data_quality_report,
    load_nsl_kdd,
)
from src.data.sequence_builder import (
    build_client_sequences,
    build_sequences_from_arrays,
)


class NSLSequenceDataset(Dataset):
    """PyTorch Dataset yielding individual (X_seq, y) connection sequence samples.

    Contract:
        __getitem__(idx) -> (torch.Tensor[L, F], torch.Tensor[])
        where:
            L = sequence length (time steps)
            F = feature dimension per time step
            y = scalar integer in {0, 1, 2, 3, 4}
    """

    def __init__(
        self,
        features: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
    ) -> None:
        if isinstance(features, np.ndarray):
            self.features = torch.from_numpy(features).float()
        else:
            self.features = features.float()

        if isinstance(labels, np.ndarray):
            self.labels = torch.from_numpy(labels).long()
        else:
            self.labels = labels.long()

        if len(self.features) != len(self.labels):
            raise ValueError(
                f"Length mismatch: {len(self.features)} features vs {len(self.labels)} labels."
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def create_dataloader(
    features: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader yielding (X_batch, y_batch).

    Output batch shapes:
        X_batch: [B, L, F]
        y_batch: [B]
    """
    dataset = NSLSequenceDataset(features, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )


def create_client_dataloaders(
    client_sequences: dict[str, tuple[np.ndarray, np.ndarray]],
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Convert client sequence arrays into a dictionary of client DataLoaders.

    Returns:
        Dictionary mapping client_id -> DataLoader yielding [B, L, F] and [B].
    """
    loaders: dict[str, DataLoader] = {}
    for client_id, (feats, lbls) in client_sequences.items():
        loaders[client_id] = create_dataloader(
            features=feats,
            labels=lbls,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )
    return loaders


def prepare_federated_pipeline(
    config: DataConfig | None = None,
) -> dict[str, Any]:
    """Execute the end-to-end NSL-KDD pipeline for Federated Learning.

    Workflow:
    1. Load KDDTrain+ and KDDTest+ files.
    2. Fit NSLDataPreprocessor strictly on KDDTrain+ (no leakage).
    3. Transform train and test connection records.
    4. Partition training records into global train vs global validation (stratified).
    5. Partition remaining train records among simulated clients using Dirichlet Non-IID.
    6. Construct windowed sequences [L, F] strictly within each client/partition.
    7. Wrap each partition in PyTorch DataLoaders.

    Args:
        config: DataConfig containing all pipeline hyperparameters.

    Returns:
        Dictionary containing:
            - 'client_train_loaders': dict[str, DataLoader] for Person 1 FL local training
            - 'val_loader': DataLoader for server-side global evaluation
            - 'test_loader': DataLoader for final model evaluation on KDDTest+
            - 'preprocessor': fitted NSLDataPreprocessor
            - 'client_distributions': pandas DataFrame detailing per-client class counts
            - 'data_quality_report': dictionary of data quality metrics
            - 'feature_dim': integer F
            - 'sequence_length': integer L
    """
    cfg = config or DataConfig()

    # 1. Ingestion
    train_df = load_nsl_kdd(cfg.raw_train_path)
    test_df = load_nsl_kdd(cfg.raw_test_path)
    quality_report = generate_data_quality_report(train_df)

    # 2. Preprocessing (fitted strictly on training records)
    preprocessor = NSLDataPreprocessor(config=cfg)
    train_feats, train_lbls = preprocessor.fit_transform(train_df)
    test_feats, test_lbls = preprocessor.transform(test_df)

    # 3. Train / Validation separation (stratified, explicit seed)
    if cfg.val_ratio > 0.0:
        tr_feats, val_feats, tr_lbls, val_lbls = train_test_split(
            train_feats,
            train_lbls,
            test_size=cfg.val_ratio,
            random_state=cfg.seed,
            stratify=train_lbls,
        )
    else:
        tr_feats, tr_lbls = train_feats, train_lbls
        val_feats, val_lbls = np.empty((0, preprocessor.feature_dim)), np.empty((0,), dtype=np.int64)

    # 4. Non-IID client partitioning
    client_records = partition_non_iid(
        features=tr_feats,
        labels=tr_lbls,
        num_clients=cfg.num_clients,
        alpha=cfg.dirichlet_alpha,
        seed=cfg.seed,
    )
    client_dist_df = compute_client_class_distribution(
        client_records, num_classes=cfg.num_classes
    )

    # 5. Sequence windowing strictly within isolated client and dataset boundaries
    client_seqs = build_client_sequences(
        client_records=client_records,
        seq_len=cfg.sequence_length,
        stride=cfg.stride,
        label_mode=cfg.label_mode,
    )

    val_seq_x, val_seq_y = build_sequences_from_arrays(
        features=val_feats,
        labels=val_lbls,
        seq_len=cfg.sequence_length,
        stride=cfg.stride,
        label_mode=cfg.label_mode,
    )

    test_seq_x, test_seq_y = build_sequences_from_arrays(
        features=test_feats,
        labels=test_lbls,
        seq_len=cfg.sequence_length,
        stride=cfg.stride,
        label_mode=cfg.label_mode,
    )

    # 6. Build PyTorch DataLoaders
    client_train_loaders = create_client_dataloaders(
        client_sequences=client_seqs,
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    val_loader = create_dataloader(
        features=val_seq_x,
        labels=val_seq_y,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    test_loader = create_dataloader(
        features=test_seq_x,
        labels=test_seq_y,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    return {
        "client_train_loaders": client_train_loaders,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "preprocessor": preprocessor,
        "client_distributions": client_dist_df,
        "data_quality_report": quality_report,
        "feature_dim": preprocessor.feature_dim,
        "sequence_length": cfg.sequence_length,
    }
