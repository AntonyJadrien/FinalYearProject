"""Unit tests for ClientUpdate dataclass and mock components."""

from pathlib import Path
import pytest
import torch

from src.federated.client_update import ClientUpdate
from tests.mocks import (
    MockDataset,
    MockModel,
    MockZKPVerifier,
    create_mock_dataloader,
    MOCK_FEAT_DIM,
    MOCK_NUM_CLASSES,
    MOCK_SEQ_LEN,
)


def test_client_update_valid_creation():
    """Test valid ClientUpdate construction and field access."""
    state = {"fc.weight": torch.randn(5, 41), "fc.bias": torch.randn(5)}
    update = ClientUpdate(
        client_id="client-0",
        round_id=1,
        model_version="global-v1",
        state_dict=state,
        num_samples=150,
        metrics={"loss": 0.35, "accuracy": 0.92},
        proof_path=Path("proofs/client_0.proof"),
    )

    assert update.client_id == "client-0"
    assert update.round_id == 1
    assert update.model_version == "global-v1"
    assert "fc.weight" in update.state_dict
    assert update.num_samples == 150
    assert update.metrics["loss"] == 0.35
    assert update.proof_path == Path("proofs/client_0.proof")


def test_client_update_invalid_client_id():
    """Test that empty client_id raises ValueError."""
    state = {"weight": torch.randn(2, 2)}
    with pytest.raises(ValueError, match="client_id must be a non-empty string"):
        ClientUpdate(
            client_id="",
            round_id=0,
            model_version="global-v0",
            state_dict=state,
            num_samples=10,
        )


def test_client_update_invalid_round_id():
    """Test that negative round_id raises ValueError."""
    state = {"weight": torch.randn(2, 2)}
    with pytest.raises(ValueError, match="round_id must be >= 0"):
        ClientUpdate(
            client_id="client-1",
            round_id=-1,
            model_version="global-v0",
            state_dict=state,
            num_samples=10,
        )


def test_client_update_invalid_model_version():
    """Test that empty model_version raises ValueError."""
    state = {"weight": torch.randn(2, 2)}
    with pytest.raises(ValueError, match="model_version must be a non-empty string"):
        ClientUpdate(
            client_id="client-1",
            round_id=1,
            model_version="",
            state_dict=state,
            num_samples=10,
        )


def test_client_update_invalid_state_dict_type():
    """Test that non-dict state_dict raises TypeError."""
    with pytest.raises(TypeError, match="state_dict must be a dict"):
        ClientUpdate(
            client_id="client-1",
            round_id=1,
            model_version="global-v1",
            state_dict=[1, 2, 3],  # type: ignore
            num_samples=10,
        )


def test_client_update_empty_state_dict():
    """Test that empty state_dict raises ValueError."""
    with pytest.raises(ValueError, match="state_dict must not be empty"):
        ClientUpdate(
            client_id="client-1",
            round_id=1,
            model_version="global-v1",
            state_dict={},
            num_samples=10,
        )


def test_client_update_invalid_num_samples():
    """Test that non-positive num_samples raises ValueError."""
    state = {"weight": torch.randn(2, 2)}
    with pytest.raises(ValueError, match="num_samples must be > 0"):
        ClientUpdate(
            client_id="client-1",
            round_id=1,
            model_version="global-v1",
            state_dict=state,
            num_samples=0,
        )

    with pytest.raises(ValueError, match="num_samples must be > 0"):
        ClientUpdate(
            client_id="client-1",
            round_id=1,
            model_version="global-v1",
            state_dict=state,
            num_samples=-5,
        )


def test_mock_model_forward_and_state():
    """Test MockModel satisfies forward, state_dict and load_state_dict."""
    model = MockModel(feature_dim=MOCK_FEAT_DIM, num_classes=MOCK_NUM_CLASSES)
    batch_size = 4
    x = torch.randn(batch_size, MOCK_SEQ_LEN, MOCK_FEAT_DIM)
    logits = model(x)

    assert logits.shape == (batch_size, MOCK_NUM_CLASSES)
    state = model.state_dict()
    assert "fc.weight" in state
    assert "fc.bias" in state
    assert state["fc.weight"].shape == (MOCK_NUM_CLASSES, MOCK_FEAT_DIM)

    # Test load_state_dict works
    new_state = {k: v.clone() * 2.0 for k, v in state.items()}
    model.load_state_dict(new_state)
    assert torch.equal(model.state_dict()["fc.weight"], new_state["fc.weight"])


def test_mock_dataset_and_dataloader():
    """Test MockDataset and create_mock_dataloader output correct shapes."""
    loader = create_mock_dataloader(
        num_samples=32,
        batch_size=8,
        seq_len=MOCK_SEQ_LEN,
        feat_dim=MOCK_FEAT_DIM,
        num_classes=MOCK_NUM_CLASSES,
    )
    assert len(loader.dataset) == 32
    batch_x, batch_y = next(iter(loader))
    assert batch_x.shape == (8, MOCK_SEQ_LEN, MOCK_FEAT_DIM)
    assert batch_y.shape == (8,)
    assert batch_y.min() >= 0
    assert batch_y.max() < MOCK_NUM_CLASSES


def test_mock_zkp_verifier():
    """Test MockZKPVerifier behavior and fail_clients filtering."""
    verifier = MockZKPVerifier(default_result=True, fail_clients={"bad-client"})
    assert verifier.verify_proof(None, client_id="good-client") is True
    assert verifier.verify_proof(None, client_id="bad-client") is False
    assert len(verifier.call_log) == 2
