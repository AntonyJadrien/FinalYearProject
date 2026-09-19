"""Unit tests for FederatedServer orchestrator."""

from pathlib import Path
import pytest
import torch

from src.federated.client_update import ClientUpdate
from src.federated.server import FederatedServer, RoundResult
from tests.mocks import (
    MockModel,
    MockZKPVerifier,
    create_mock_dataloader,
)


def test_server_initialization():
    """Verify server initialization defaults and bounds checking."""
    model = MockModel()
    server = FederatedServer(model=model, initial_round=0, version_prefix="global-v")

    assert server.current_round == 0
    assert server.model_version == "global-v0"
    assert len(server.history) == 0

    with pytest.raises(ValueError, match="initial_round must be >= 0"):
        FederatedServer(model=model, initial_round=-1)

    with pytest.raises(ValueError, match="min_clients_for_aggregation must be >= 1"):
        FederatedServer(model=model, min_clients_for_aggregation=0)


def test_server_successful_round():
    """Verify successful round aggregates updates, advances round, and updates version."""
    model = MockModel()
    server = FederatedServer(model=model, initial_round=1, min_clients_for_aggregation=2)

    init_params = server.get_global_parameters()

    # Create two valid client updates with slightly modified weights
    upd1_state = {k: v.clone() + 1.0 for k, v in init_params.items()}
    upd2_state = {k: v.clone() + 2.0 for k, v in init_params.items()}

    upd1 = ClientUpdate(
        client_id="c1",
        round_id=1,
        model_version="global-v1",
        state_dict=upd1_state,
        num_samples=100,
    )
    upd2 = ClientUpdate(
        client_id="c2",
        round_id=1,
        model_version="global-v1",
        state_dict=upd2_state,
        num_samples=100,
    )

    result = server.process_round([upd1, upd2])

    assert isinstance(result, RoundResult)
    assert result.aggregation_performed is True
    assert result.round_id == 1
    assert result.model_version_before == "global-v1"
    assert result.model_version_after == "global-v2"
    assert result.accepted_clients == ["c1", "c2"]
    assert len(result.rejected_clients) == 0
    assert server.current_round == 2
    assert server.model_version == "global-v2"

    # Verify global parameters were updated to the average: init + 1.5
    new_params = server.get_global_parameters()
    expected_weight = init_params["fc.weight"] + 1.5
    assert torch.allclose(new_params["fc.weight"], expected_weight)


def test_server_rejects_version_mismatch():
    """Verify updates with wrong model_version are rejected."""
    model = MockModel()
    server = FederatedServer(model=model, initial_round=2, min_clients_for_aggregation=1)

    init_params = server.get_global_parameters()
    stale_update = ClientUpdate(
        client_id="stale-client",
        round_id=2,
        model_version="global-v1",  # expects global-v2
        state_dict=init_params,
        num_samples=50,
    )

    result = server.process_round([stale_update])

    assert result.aggregation_performed is False
    assert "stale-client" in result.rejected_clients
    assert "Model version mismatch" in result.rejected_clients["stale-client"]
    assert server.current_round == 2  # round did not advance


def test_server_zkp_verification_rejection():
    """Verify that failing ZKP proof causes update rejection and is excluded from FedAvg."""
    model = MockModel()
    verifier = MockZKPVerifier(default_result=True, fail_clients={"malicious-client"})
    server = FederatedServer(
        model=model,
        initial_round=1,
        min_clients_for_aggregation=1,
        verifier=verifier,
    )

    init_params = server.get_global_parameters()
    honest_state = {k: v.clone() + 1.0 for k, v in init_params.items()}
    malicious_state = {k: v.clone() + 999.0 for k, v in init_params.items()}

    honest_update = ClientUpdate(
        client_id="honest-client",
        round_id=1,
        model_version="global-v1",
        state_dict=honest_state,
        num_samples=100,
        proof_path=Path("proofs/honest.proof"),
    )
    malicious_update = ClientUpdate(
        client_id="malicious-client",
        round_id=1,
        model_version="global-v1",
        state_dict=malicious_state,
        num_samples=100,
        proof_path=Path("proofs/fake.proof"),
    )

    result = server.process_round([honest_update, malicious_update])

    assert result.aggregation_performed is True
    assert result.accepted_clients == ["honest-client"]
    assert "malicious-client" in result.rejected_clients
    assert "ZKP verification failed" in result.rejected_clients["malicious-client"]

    # Global model should reflect ONLY the honest client's update (+1.0), not the malicious one (+999.0)
    new_params = server.get_global_parameters()
    expected_weight = init_params["fc.weight"] + 1.0
    assert torch.allclose(new_params["fc.weight"], expected_weight)


def test_server_quorum_failure():
    """Verify that when accepted clients < min_clients, aggregation is skipped."""
    model = MockModel()
    server = FederatedServer(model=model, initial_round=1, min_clients_for_aggregation=3)

    init_params = server.get_global_parameters()
    upd1 = ClientUpdate(
        client_id="c1",
        round_id=1,
        model_version="global-v1",
        state_dict=init_params,
        num_samples=10,
    )

    result = server.process_round([upd1])  # only 1 update, needs 3
    assert result.aggregation_performed is False
    assert server.current_round == 1  # did not advance


def test_server_evaluation_metric_tracking():
    """Verify server evaluates global model on eval_loader when provided."""
    model = MockModel()
    eval_loader = create_mock_dataloader(num_samples=20, batch_size=10)
    server = FederatedServer(
        model=model,
        initial_round=1,
        min_clients_for_aggregation=1,
        eval_loader=eval_loader,
    )

    init_params = server.get_global_parameters()
    upd = ClientUpdate(
        client_id="c1",
        round_id=1,
        model_version="global-v1",
        state_dict=init_params,
        num_samples=10,
    )

    result = server.process_round([upd])
    assert "loss" in result.server_eval_metrics
    assert "accuracy" in result.server_eval_metrics


def test_server_with_real_zkp_verifier(tmp_path):
    """Verify that FederatedServer works with the real cryptographic ZKPVerifier."""
    import json
    from src.zkp.config import ZKPConfig
    from src.zkp.prover import ZKPProver
    from src.zkp.verifier import ZKPVerifier

    model = MockModel()
    server_model = MockModel()
    prover = ZKPProver(artifacts_dir=tmp_path / "zkp_server_test", config=ZKPConfig(scale=7))

    # Generate real proof for client-1
    real_proof_path = prover.generate_proof(
        model=model,
        client_id="c1",
        round_id=1,
        witness_data=torch.randn(1, 10, 41),
        input_shape=(1, 10, 41),
    )

    # Create tampered proof for client-2
    tampered_path = tmp_path / "zkp_server_test" / "proof_c2_r1.json"
    with open(real_proof_path, "r", encoding="utf-8") as f:
        tampered_data = json.load(f)
    if "proof" in tampered_data:
        tampered_data["proof"] = [0] * len(tampered_data["proof"])
    else:
        tampered_data["tampered"] = True
    with open(tampered_path, "w", encoding="utf-8") as f:
        json.dump(tampered_data, f)

    real_verifier = ZKPVerifier(
        settings_path=prover.paths.settings_path,
        vk_path=prover.paths.vk_path,
        srs_path=prover.paths.srs_path,
    )

    server = FederatedServer(
        model=server_model,
        initial_round=1,
        min_clients_for_aggregation=1,
        verifier=real_verifier,
    )

    init_params = server.get_global_parameters()
    upd1_state = {k: v.clone() + 0.5 for k, v in init_params.items()}
    upd2_state = {k: v.clone() + 99.0 for k, v in init_params.items()}

    upd1 = ClientUpdate(
        client_id="c1",
        round_id=1,
        model_version="global-v1",
        state_dict=upd1_state,
        num_samples=100,
        proof_path=real_proof_path,
    )
    upd2 = ClientUpdate(
        client_id="c2",
        round_id=1,
        model_version="global-v1",
        state_dict=upd2_state,
        num_samples=100,
        proof_path=tampered_path,
    )

    result = server.process_round([upd1, upd2])

    assert result.aggregation_performed is True
    assert result.accepted_clients == ["c1"]
    assert "c2" in result.rejected_clients
    assert "ZKP verification failed" in result.rejected_clients["c2"]
    # Aggregated weight must reflect ONLY c1
    new_params = server.get_global_parameters()
    expected_weight = init_params["fc.weight"] + 0.5
    assert torch.allclose(new_params["fc.weight"], expected_weight)

