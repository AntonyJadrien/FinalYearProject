"""Unit tests for federated client update validation logic."""

import pytest
import torch

from src.federated.client_update import ClientUpdate
from src.federated.validation import (
    ValidationResult,
    validate_client_update,
    validate_model_version,
    validate_round_id,
    validate_state_dict_structure,
)
from tests.mocks import MockModel


@pytest.fixture
def reference_model():
    """Provides a fresh MockModel and its state_dict."""
    model = MockModel()
    return model, model.state_dict()


def test_validate_model_version_success():
    update = ClientUpdate(
        client_id="client-1",
        round_id=1,
        model_version="global-v1",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    res = validate_model_version(update, "global-v1")
    assert res.is_valid is True
    assert res.reason is None


def test_validate_model_version_failure():
    update = ClientUpdate(
        client_id="client-1",
        round_id=1,
        model_version="global-v0",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    res = validate_model_version(update, "global-v1")
    assert res.is_valid is False
    assert "Model version mismatch" in res.reason
    assert "expected 'global-v1', got 'global-v0'" in res.reason


def test_validate_round_id_success():
    update = ClientUpdate(
        client_id="client-1",
        round_id=2,
        model_version="global-v2",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    res = validate_round_id(update, 2)
    assert res.is_valid is True
    assert res.reason is None


def test_validate_round_id_failure():
    update = ClientUpdate(
        client_id="client-1",
        round_id=1,
        model_version="global-v2",
        state_dict={"w": torch.tensor([1.0])},
        num_samples=10,
    )
    res = validate_round_id(update, 2)
    assert res.is_valid is False
    assert "Round ID mismatch" in res.reason
    assert "expected 2, got 1" in res.reason


def test_validate_state_dict_structure_success(reference_model):
    _, ref_state = reference_model
    cand_state = {k: v.clone() for k, v in ref_state.items()}
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is True


def test_validate_state_dict_missing_keys(reference_model):
    _, ref_state = reference_model
    # Remove one key
    cand_state = {k: v.clone() for k, v in ref_state.items() if k != "fc.bias"}
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is False
    assert "missing parameters" in res.reason
    assert "fc.bias" in res.reason


def test_validate_state_dict_unexpected_keys(reference_model):
    _, ref_state = reference_model
    cand_state = {k: v.clone() for k, v in ref_state.items()}
    cand_state["rogue_layer.weight"] = torch.zeros(10)
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is False
    assert "unexpected parameters" in res.reason
    assert "rogue_layer.weight" in res.reason


def test_validate_state_dict_shape_mismatch(reference_model):
    _, ref_state = reference_model
    cand_state = {k: v.clone() for k, v in ref_state.items()}
    # Change shape of fc.weight
    cand_state["fc.weight"] = torch.randn(2, 2)
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is False
    assert "Shape mismatch for parameter 'fc.weight'" in res.reason


def test_validate_state_dict_non_tensor(reference_model):
    _, ref_state = reference_model
    cand_state = {k: v.clone() for k, v in ref_state.items()}
    cand_state["fc.bias"] = [1.0, 2.0]  # not a tensor
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is False
    assert "not a torch.Tensor" in res.reason


def test_validate_state_dict_nan_values(reference_model):
    _, ref_state = reference_model
    cand_state = {k: v.clone() for k, v in ref_state.items()}
    cand_state["fc.weight"][0, 0] = float("nan")
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is False
    assert "contains NaN values" in res.reason


def test_validate_state_dict_inf_values(reference_model):
    _, ref_state = reference_model
    cand_state = {k: v.clone() for k, v in ref_state.items()}
    cand_state["fc.bias"][0] = float("inf")
    res = validate_state_dict_structure(cand_state, ref_state, client_id="client-1")
    assert res.is_valid is False
    assert "contains Inf values" in res.reason


def test_validate_state_dict_empty():
    res = validate_state_dict_structure({}, {"w": torch.tensor([1.0])}, client_id="c")
    assert res.is_valid is False
    assert "empty or invalid" in res.reason


def test_validate_client_update_full_pipeline(reference_model):
    _, ref_state = reference_model
    valid_state = {k: v.clone() for k, v in ref_state.items()}

    valid_update = ClientUpdate(
        client_id="client-1",
        round_id=3,
        model_version="global-v3",
        state_dict=valid_state,
        num_samples=50,
    )

    # Valid case
    res = validate_client_update(
        valid_update,
        expected_version="global-v3",
        expected_round=3,
        reference_state_dict=ref_state,
    )
    assert res.is_valid is True

    # Version mismatch case
    res_ver = validate_client_update(
        valid_update,
        expected_version="global-v4",
        expected_round=3,
        reference_state_dict=ref_state,
    )
    assert res_ver.is_valid is False
    assert "Model version mismatch" in res_ver.reason

    # Round mismatch case
    res_rnd = validate_client_update(
        valid_update,
        expected_version="global-v3",
        expected_round=4,
        reference_state_dict=ref_state,
    )
    assert res_rnd.is_valid is False
    assert "Round ID mismatch" in res_rnd.reason

    # State dict corruption case
    bad_state = {k: v.clone() for k, v in ref_state.items()}
    bad_state["fc.weight"] = torch.randn(1, 1)
    bad_update = ClientUpdate(
        client_id="client-2",
        round_id=3,
        model_version="global-v3",
        state_dict=bad_state,
        num_samples=50,
    )
    res_struct = validate_client_update(
        bad_update,
        expected_version="global-v3",
        expected_round=3,
        reference_state_dict=ref_state,
    )
    assert res_struct.is_valid is False
    assert "Shape mismatch" in res_struct.reason
