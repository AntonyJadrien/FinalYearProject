"""Unit tests for FederatedClient local training and update production."""

from pathlib import Path
import pytest
import torch

from src.federated.client import FederatedClient
from src.federated.client_update import ClientUpdate
from tests.mocks import (
    MockModel,
    create_mock_dataloader,
    MOCK_FEAT_DIM,
    MOCK_NUM_CLASSES,
)


class DummyProver:
    """Dummy ZKP prover for testing prover invocation in client.fit()."""

    def __init__(self, return_path: Path = Path("dummy.proof")):
        self.return_path = return_path
        self.called_with = None

    def generate_proof(
        self,
        model: torch.nn.Module,
        client_id: str,
        round_id: int,
        witness_data=None,
    ) -> Path:
        self.called_with = {
            "client_id": client_id,
            "round_id": round_id,
            "witness_data": witness_data,
        }
        return self.return_path


def test_client_initialization():
    """Verify client initialization and argument validation."""
    model = MockModel()
    loader = create_mock_dataloader(num_samples=20)

    client = FederatedClient(
        client_id="c1",
        model=model,
        train_loader=loader,
        epochs=2,
        lr=0.01,
    )
    assert client.client_id == "c1"
    assert client.epochs == 2
    assert client.lr == 0.01

    with pytest.raises(ValueError, match="client_id must be a non-empty string"):
        FederatedClient(client_id="", model=model, train_loader=loader)

    with pytest.raises(ValueError, match="epochs must be > 0"):
        FederatedClient(client_id="c1", model=model, train_loader=loader, epochs=0)

    with pytest.raises(ValueError, match="lr must be > 0"):
        FederatedClient(client_id="c1", model=model, train_loader=loader, lr=-0.1)


def test_client_set_and_get_parameters():
    """Verify parameters can be set and retrieved as clean detached tensors."""
    model = MockModel()
    loader = create_mock_dataloader(num_samples=16)
    client = FederatedClient(client_id="c1", model=model, train_loader=loader)

    new_weights = {
        "fc.weight": torch.full((MOCK_NUM_CLASSES, MOCK_FEAT_DIM), 3.14),
        "fc.bias": torch.full((MOCK_NUM_CLASSES,), 1.59),
    }
    client.set_parameters(new_weights)
    retrieved = client.get_parameters()

    assert torch.allclose(retrieved["fc.weight"], new_weights["fc.weight"])
    assert torch.allclose(retrieved["fc.bias"], new_weights["fc.bias"])
    # Ensure detached
    assert retrieved["fc.weight"].requires_grad is False


def test_client_fit_updates_weights_and_returns_update():
    """Verify client.fit() trains on data, modifies weights, and returns ClientUpdate."""
    torch.manual_seed(42)
    model = MockModel()
    train_loader = create_mock_dataloader(num_samples=40, batch_size=8)
    client = FederatedClient(
        client_id="client-0",
        model=model,
        train_loader=train_loader,
        epochs=2,
        lr=0.05,
    )

    initial_params = client.get_parameters()

    update = client.fit(
        global_parameters=initial_params,
        round_id=1,
        model_version="global-v1",
    )

    assert isinstance(update, ClientUpdate)
    assert update.client_id == "client-0"
    assert update.round_id == 1
    assert update.model_version == "global-v1"
    assert update.num_samples == 40
    assert "train_loss" in update.metrics
    assert "train_accuracy" in update.metrics
    assert update.proof_path is None

    # Verify weights actually changed due to optimization
    weights_changed = not torch.equal(
        initial_params["fc.weight"], update.state_dict["fc.weight"]
    )
    assert weights_changed, "Model weights did not change after local training."


def test_client_fit_with_zkp_prover():
    """Verify client.fit() calls prover and sets proof_path."""
    model = MockModel()
    train_loader = create_mock_dataloader(num_samples=16)
    prover = DummyProver(return_path=Path("proofs/test.proof"))

    client = FederatedClient(
        client_id="client-zkp",
        model=model,
        train_loader=train_loader,
        prover=prover,
    )

    update = client.fit(
        global_parameters=client.get_parameters(),
        round_id=2,
        model_version="global-v2",
        witness_data={"sample": 123},
    )

    assert update.proof_path == Path("proofs/test.proof")
    assert prover.called_with is not None
    assert prover.called_with["client_id"] == "client-zkp"
    assert prover.called_with["round_id"] == 2
    assert prover.called_with["witness_data"] == {"sample": 123}


def test_client_evaluate():
    """Verify client evaluate computes loss and accuracy."""
    model = MockModel()
    train_loader = create_mock_dataloader(num_samples=20, batch_size=10)
    val_loader = create_mock_dataloader(num_samples=20, batch_size=10)

    client = FederatedClient(
        client_id="c1",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    metrics = client.evaluate()
    assert "loss" in metrics
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] >= 0.0
