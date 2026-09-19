"""Integration tests for the complete Federated Learning lifecycle (Client -> Server -> FedAvg)."""

import pytest
import torch

from src.federated.client import FederatedClient
from src.federated.server import FederatedServer
from tests.mocks import (
    MockModel,
    create_mock_dataloader,
)


def test_multi_round_federated_training_loop():
    """Verify an end-to-end multi-round federated training run with 3 clients.

    Simulates:
    - 3 clients with private datasets of different sizes (50, 100, 150 samples).
    - 3 full federated rounds of broadcast -> local fit -> validation -> FedAvg.
    - Global model convergence and audit history tracking.
    """
    torch.manual_seed(42)

    # 1. Initialize Server
    server_model = MockModel()
    server_eval_loader = create_mock_dataloader(num_samples=60, batch_size=15, seed=999)
    server = FederatedServer(
        model=server_model,
        initial_round=0,
        version_prefix="global-v",
        min_clients_for_aggregation=2,
        eval_loader=server_eval_loader,
    )

    # 2. Initialize 3 Clients with distinct private datasets
    clients = [
        FederatedClient(
            client_id="client-0",
            model=MockModel(),
            train_loader=create_mock_dataloader(num_samples=50, batch_size=10, seed=10),
            epochs=1,
            lr=0.01,
        ),
        FederatedClient(
            client_id="client-1",
            model=MockModel(),
            train_loader=create_mock_dataloader(num_samples=100, batch_size=10, seed=20),
            epochs=1,
            lr=0.01,
        ),
        FederatedClient(
            client_id="client-2",
            model=MockModel(),
            train_loader=create_mock_dataloader(num_samples=150, batch_size=10, seed=30),
            epochs=1,
            lr=0.01,
        ),
    ]

    initial_weights = server.get_global_parameters()["fc.weight"].clone()

    # 3. Execute 3 federated rounds
    num_rounds = 3
    for r in range(num_rounds):
        expected_round = r
        expected_version = f"global-v{r}"

        assert server.current_round == expected_round
        assert server.model_version == expected_version

        # Broadcast
        global_params = server.get_global_parameters()

        # Local client training
        round_updates = []
        for client in clients:
            update = client.fit(
                global_parameters=global_params,
                round_id=server.current_round,
                model_version=server.model_version,
            )
            round_updates.append(update)

        # Server round processing
        round_result = server.process_round(round_updates)

        # Verification of round outcomes
        assert round_result.aggregation_performed is True
        assert round_result.round_id == expected_round
        assert round_result.model_version_before == expected_version
        assert round_result.model_version_after == f"global-v{r + 1}"
        assert set(round_result.accepted_clients) == {"client-0", "client-1", "client-2"}
        assert len(round_result.rejected_clients) == 0
        assert round_result.num_accepted_samples == 300  # 50 + 100 + 150
        assert "accuracy" in round_result.server_eval_metrics

    # Verify history and progression
    assert len(server.history) == num_rounds
    assert server.current_round == 3
    assert server.model_version == "global-v3"

    # Verify model parameters evolved from initial state
    final_weights = server.get_global_parameters()["fc.weight"]
    assert not torch.equal(initial_weights, final_weights)


def test_federated_round_with_adversarial_client():
    """Verify that an adversarial client attempting a weight poisoning attack is rejected,
    while honest clients are accepted and aggregated without corrupting the global model.
    """
    server = FederatedServer(
        model=MockModel(),
        initial_round=1,
        min_clients_for_aggregation=2,
    )

    honest_client_1 = FederatedClient(
        client_id="honest-1",
        model=MockModel(),
        train_loader=create_mock_dataloader(num_samples=30),
    )
    honest_client_2 = FederatedClient(
        client_id="honest-2",
        model=MockModel(),
        train_loader=create_mock_dataloader(num_samples=30),
    )

    global_params = server.get_global_parameters()

    upd_honest_1 = honest_client_1.fit(global_params, 1, "global-v1")
    upd_honest_2 = honest_client_2.fit(global_params, 1, "global-v1")

    # Malicious client craft: Nan/Inf injection and corrupted dimensions
    poisoned_state = {k: v.clone() for k, v in global_params.items()}
    poisoned_state["fc.weight"][0, 0] = float("nan")

    from src.federated.client_update import ClientUpdate
    poisoned_update = ClientUpdate(
        client_id="malicious-node",
        round_id=1,
        model_version="global-v1",
        state_dict=poisoned_state,
        num_samples=500,
    )

    result = server.process_round([upd_honest_1, upd_honest_2, poisoned_update])

    assert result.aggregation_performed is True
    assert set(result.accepted_clients) == {"honest-1", "honest-2"}
    assert "malicious-node" in result.rejected_clients
    assert "contains NaN" in result.rejected_clients["malicious-node"]

    # Global model must be free of NaN values
    current_params = server.get_global_parameters()
    assert not torch.isnan(current_params["fc.weight"]).any()
    assert not torch.isinf(current_params["fc.weight"]).any()
