"""Unit tests for Federated Averaging (FedAvg) aggregation."""

import pytest
import torch

from src.federated.client_update import ClientUpdate
from src.federated.fedavg import fed_avg
from tests.mocks import MockModel


def test_fedavg_single_update():
    """Aggregating a single update should return identical tensors."""
    state = {
        "w": torch.tensor([1.0, 2.0, 3.0]),
        "b": torch.tensor([0.5]),
    }
    update = ClientUpdate(
        client_id="c1",
        round_id=1,
        model_version="v1",
        state_dict=state,
        num_samples=100,
    )

    aggregated = fed_avg([update])
    assert torch.allclose(aggregated["w"], state["w"])
    assert torch.allclose(aggregated["b"], state["b"])


def test_fedavg_mathematical_correctness():
    """Verify sample-weighted averaging formula:
    w_global = (100 * 10.0 + 300 * 20.0) / 400 = 17.5
    b_global = (100 * 2.0 + 300 * -2.0) / 400 = -1.0
    """
    state_a = {
        "w": torch.tensor([10.0, 10.0]),
        "b": torch.tensor([2.0]),
    }
    state_b = {
        "w": torch.tensor([20.0, 20.0]),
        "b": torch.tensor([-2.0]),
    }

    upd_a = ClientUpdate(
        client_id="cA",
        round_id=1,
        model_version="v1",
        state_dict=state_a,
        num_samples=100,
    )
    upd_b = ClientUpdate(
        client_id="cB",
        round_id=1,
        model_version="v1",
        state_dict=state_b,
        num_samples=300,
    )

    aggregated = fed_avg([upd_a, upd_b])
    expected_w = torch.tensor([17.5, 17.5])
    expected_b = torch.tensor([-1.0])

    assert torch.allclose(aggregated["w"], expected_w)
    assert torch.allclose(aggregated["b"], expected_b)


def test_fedavg_with_mock_model():
    """Test aggregation with actual MockModel parameters."""
    model_a = MockModel()
    model_b = MockModel()
    model_c = MockModel()

    upd_a = ClientUpdate(
        client_id="cA",
        round_id=1,
        model_version="v1",
        state_dict=model_a.state_dict(),
        num_samples=50,
    )
    upd_b = ClientUpdate(
        client_id="cB",
        round_id=1,
        model_version="v1",
        state_dict=model_b.state_dict(),
        num_samples=50,
    )
    upd_c = ClientUpdate(
        client_id="cC",
        round_id=1,
        model_version="v1",
        state_dict=model_c.state_dict(),
        num_samples=100,
    )

    aggregated = fed_avg([upd_a, upd_b, upd_c])
    assert set(aggregated.keys()) == set(model_a.state_dict().keys())
    for k in aggregated:
        assert aggregated[k].shape == model_a.state_dict()[k].shape

    # Also test that the new state_dict can be loaded back into a model
    new_model = MockModel()
    new_model.load_state_dict(aggregated)


def test_fedavg_with_reference_state():
    """Verify fed_avg succeeds when explicit reference_state_dict is passed."""
    model = MockModel()
    ref_state = model.state_dict()
    update = ClientUpdate(
        client_id="c1",
        round_id=1,
        model_version="v1",
        state_dict={k: v.clone() for k, v in ref_state.items()},
        num_samples=100,
    )

    aggregated = fed_avg([update], reference_state_dict=ref_state)
    assert set(aggregated.keys()) == set(ref_state.keys())


def test_fedavg_empty_list_error():
    """fed_avg must raise ValueError on empty updates."""
    with pytest.raises(ValueError, match="Cannot aggregate an empty list"):
        fed_avg([])


def test_fedavg_version_mismatch_error():
    """fed_avg must raise ValueError if updates have different model versions."""
    upd_a = ClientUpdate(
        client_id="cA",
        round_id=1,
        model_version="v1",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    upd_b = ClientUpdate(
        client_id="cB",
        round_id=1,
        model_version="v2",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    with pytest.raises(ValueError, match="mismatched model versions"):
        fed_avg([upd_a, upd_b])


def test_fedavg_shape_mismatch_error():
    """fed_avg must raise ValueError if an update has wrong tensor shape."""
    upd_a = ClientUpdate(
        client_id="cA",
        round_id=1,
        model_version="v1",
        state_dict={"w": torch.tensor([1.0, 2.0])},
        num_samples=10,
    )
    upd_b = ClientUpdate(
        client_id="cB",
        round_id=1,
        model_version="v1",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    with pytest.raises(ValueError, match="Incompatible update"):
        fed_avg([upd_a, upd_b])


def test_fedavg_missing_key_error():
    """fed_avg must raise ValueError if an update is missing a parameter key."""
    upd_a = ClientUpdate(
        client_id="cA",
        round_id=1,
        model_version="v1",
        state_dict={"w": torch.tensor([1.0]), "b": torch.tensor([0.0])},
        num_samples=10,
    )
    upd_b = ClientUpdate(
        client_id="cB",
        round_id=1,
        model_version="v1",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    with pytest.raises(ValueError, match="Incompatible update"):
        fed_avg([upd_a, upd_b])
