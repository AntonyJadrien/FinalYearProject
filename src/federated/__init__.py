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

from src.federated.client_update import ClientUpdate

__all__ = [
    "ClientUpdate",
]
