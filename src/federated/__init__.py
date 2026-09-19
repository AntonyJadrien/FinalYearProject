"""
Federated Learning module for privacy-preserving network intrusion detection.

This package provides the federated learning orchestration layer:
- ClientUpdate: canonical representation of a client's contribution
- validation: structural and version validation of model updates
- fedavg: weighted Federated Averaging aggregation
- client: federated client abstraction (local training + update production)
- server: federated server/orchestrator (round management + aggregation)

This module is model-agnostic and data-agnostic. It consumes any
torch.nn.Module via state_dict() / load_state_dict() and any
torch.utils.data.DataLoader.
"""

from src.federated.client import FederatedClient, ZKPProverProtocol
from src.federated.client_update import ClientUpdate
from src.federated.fedavg import fed_avg
from src.federated.server import (
    FederatedServer,
    RoundResult,
    ZKPVerifierProtocol,
)
from src.federated.validation import (
    ValidationResult,
    validate_client_update,
    validate_model_version,
    validate_round_id,
    validate_state_dict_structure,
)

__all__ = [
    "ClientUpdate",
    "FederatedClient",
    "FederatedServer",
    "RoundResult",
    "ValidationResult",
    "ZKPProverProtocol",
    "ZKPVerifierProtocol",
    "fed_avg",
    "validate_client_update",
    "validate_model_version",
    "validate_round_id",
    "validate_state_dict_structure",
]
