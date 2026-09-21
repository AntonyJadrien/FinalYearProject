"""Integration tests for NSLSequenceDataset, DataLoader, Model compatibility, and Federated Learning."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.config import DataConfig
from src.data.dataset import (
    NSLSequenceDataset,
    create_client_dataloaders,
    create_dataloader,
    prepare_federated_pipeline,
)
from src.federated.client import FederatedClient
from src.federated.server import FederatedServer
from tests.mocks import MockModel


@pytest.fixture
def synthetic_pipeline_data():
    """Create small synthetic sequences for testing Dataset and DataLoader contracts."""
    num_samples = 50
    seq_len = 8
    feat_dim = 16
    num_classes = 5

    X = np.random.randn(num_samples, seq_len, feat_dim).astype(np.float32)
    y = np.random.randint(0, num_classes, size=(num_samples,)).astype(np.int64)
    return X, y, seq_len, feat_dim, num_classes


def test_dataset_single_sample_shapes(synthetic_pipeline_data):
    """Verify single sample contract: X: [L, F], y: scalar int."""
    X, y, seq_len, feat_dim, _ = synthetic_pipeline_data
    dataset = NSLSequenceDataset(X, y)

    assert len(dataset) == len(y)
    sample_x, sample_y = dataset[0]

    assert isinstance(sample_x, torch.Tensor)
    assert isinstance(sample_y, torch.Tensor)
    assert sample_x.shape == (seq_len, feat_dim)
    assert sample_y.ndim == 0
    assert 0 <= sample_y.item() <= 4


def test_dataloader_batch_shapes(synthetic_pipeline_data):
    """Verify DataLoader batch contract: X: [B, L, F], y: [B] (not hardcoding B)."""
    X, y, seq_len, feat_dim, _ = synthetic_pipeline_data
    batch_size = 16
    loader = create_dataloader(X, y, batch_size=batch_size, shuffle=False)

    for batch_idx, (batch_x, batch_y) in enumerate(loader):
        # Dimensionality assertions
        assert batch_x.ndim == 3, f"Expected 3D tensor [B, L, F], got ndim={batch_x.ndim}"
        assert batch_y.ndim == 1, f"Expected 1D tensor [B], got ndim={batch_y.ndim}"

        B = batch_y.shape[0]
        # B can vary for the last batch
        assert B <= batch_size
        assert batch_x.shape == (B, seq_len, feat_dim)
        assert batch_y.shape == (B,)


def test_model_interface_compatibility(synthetic_pipeline_data):
    """Verify Person 2 model interface: logits = model(X) with [B, L, F] -> [B, 5]."""
    X, y, seq_len, feat_dim, num_classes = synthetic_pipeline_data
    loader = create_dataloader(X, y, batch_size=12, shuffle=False)

    # Use MockModel configured with pipeline's feature_dim
    model = MockModel(feature_dim=feat_dim, num_classes=num_classes)
    batch_x, batch_y = next(iter(loader))

    logits = model(batch_x)
    assert logits.shape == (batch_x.shape[0], num_classes)
    assert logits.dtype == torch.float32

    # Verify loss calculation
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, batch_y)
    assert loss.item() >= 0.0


def test_federated_client_integration(synthetic_pipeline_data):
    """Verify Person 1's FederatedClient can train on our client DataLoader."""
    X, y, _, feat_dim, num_classes = synthetic_pipeline_data
    train_loader = create_dataloader(X, y, batch_size=16, shuffle=True)

    model = MockModel(feature_dim=feat_dim, num_classes=num_classes)
    client = FederatedClient(
        client_id="client_test",
        model=model,
        train_loader=train_loader,
        epochs=2,
        lr=1e-3,
    )

    # Train epoch
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss, acc = client.train_epoch(optimizer)

    assert isinstance(loss, float)
    assert isinstance(acc, float)
    assert loss >= 0.0
    assert 0.0 <= acc <= 1.0

    # Fit round
    global_params = {k: v.clone() for k, v in model.state_dict().items()}
    update = client.fit(global_params, round_id=1, model_version="v1.0")

    assert update.client_id == "client_test"
    assert update.round_id == 1
    assert update.num_samples == len(y)
    assert "fc.weight" in update.state_dict


def test_federated_server_round_integration(synthetic_pipeline_data):
    """Verify Person 1's FederatedServer aggregates updates from multiple client loaders."""
    X, y, _, feat_dim, num_classes = synthetic_pipeline_data

    # Split synthetic data between 2 clients
    half = len(X) // 2
    c1_loader = create_dataloader(X[:half], y[:half], batch_size=8)
    c2_loader = create_dataloader(X[half:], y[half:], batch_size=8)
    eval_loader = create_dataloader(X, y, batch_size=16)

    server_model = MockModel(feature_dim=feat_dim, num_classes=num_classes)
    server = FederatedServer(
        model=server_model,
        initial_round=1,
        min_clients_for_aggregation=2,
        eval_loader=eval_loader,
    )

    global_params = server.get_global_parameters()

    # Train client 1
    client1 = FederatedClient("c1", MockModel(feat_dim, num_classes), c1_loader, epochs=1)
    upd1 = client1.fit(global_params, round_id=1, model_version="global-v1")

    # Train client 2
    client2 = FederatedClient("c2", MockModel(feat_dim, num_classes), c2_loader, epochs=1)
    upd2 = client2.fit(global_params, round_id=1, model_version="global-v1")

    # Server aggregation
    result = server.process_round([upd1, upd2])

    assert result.aggregation_performed is True
    assert result.accepted_clients == ["c1", "c2"]
    assert server.current_round == 2
    assert "accuracy" in result.server_eval_metrics


def test_prepare_federated_pipeline_end_to_end():
    """Verify complete end-to-end data pipeline on available NSL-KDD dataset."""
    config = DataConfig(
        sequence_length=10,
        stride=1,
        categorical_encoding="ordinal",  # fast ordinal for integration test F=41
        num_clients=3,
        dirichlet_alpha=0.5,
        val_ratio=0.1,
        batch_size=64,
        seed=42,
    )

    # Check if raw files exist
    if not config.raw_train_path.exists() or not config.raw_test_path.exists():
        pytest.skip("Raw NSL-KDD files not found in data/raw.")

    pipeline_out = prepare_federated_pipeline(config)

    assert "client_train_loaders" in pipeline_out
    assert "val_loader" in pipeline_out
    assert "test_loader" in pipeline_out
    assert len(pipeline_out["client_train_loaders"]) == 3
    assert pipeline_out["feature_dim"] == 41
    assert pipeline_out["sequence_length"] == 10

    # Verify client 1 loader
    c1_loader = pipeline_out["client_train_loaders"]["client_1"]
    batch_x, batch_y = next(iter(c1_loader))
    assert batch_x.ndim == 3
    assert batch_x.shape[1:] == (10, 41)
    assert batch_y.ndim == 1
    assert len(batch_y) == batch_x.shape[0]

    # Verify test loader
    test_loader = pipeline_out["test_loader"]
    test_x, test_y = next(iter(test_loader))
    assert test_x.shape[1:] == (10, 41)
    assert test_y.ndim == 1
