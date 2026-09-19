"""
Federated server / orchestrator.

Coordinates federated learning rounds:
1. Maintains global model state and versioning (e.g., 'global-v0', 'global-v1').
2. Broadcasts current global parameters to clients.
3. Collects candidate client updates.
4. Enforces strict sequential validation:
   - Structural and version validation (model version, round ID, parameter shapes, NaN/Inf).
   - ZKP proof verification (if verifier is configured).
5. Rejects any invalid or unverified updates with explicit logging.
6. Aggregates accepted updates using weighted FedAvg.
7. Updates global model, advances round, and records comprehensive round audit logs.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.federated.client_update import ClientUpdate
from src.federated.fedavg import fed_avg
from src.federated.validation import validate_client_update

logger = logging.getLogger(__name__)


@runtime_checkable
class ZKPVerifierProtocol(Protocol):
    """Protocol defining the ZKP verifier interface consumed by FederatedServer."""

    def verify_proof(
        self,
        proof_path: Path | None,
        client_id: str = "",
    ) -> bool:
        """Verify the ZKP proof for a given client update.

        Returns:
            True if the proof is verified, False otherwise.
        """
        ...


@dataclass
class RoundResult:
    """Summary of an executed federated round."""

    round_id: int
    model_version_before: str
    model_version_after: str
    accepted_clients: list[str] = field(default_factory=list)
    rejected_clients: dict[str, str] = field(default_factory=dict)
    num_accepted_samples: int = 0
    server_eval_metrics: dict[str, float] = field(default_factory=dict)
    aggregation_performed: bool = False


class FederatedServer:
    """Federated Learning orchestrator.

    Attributes:
        model: Central global neural network.
        current_round: Integer round counter (starting at initial_round).
        version_prefix: String prefix for version strings (default: 'global-v').
        min_clients_for_aggregation: Minimum accepted updates required to aggregate.
        verifier: Optional ZKP verifier instance.
        eval_loader: Optional server-side evaluation DataLoader.
        criterion: Loss criterion for server-side evaluation.
        device: Torch device ('cpu' or 'cuda').
        history: Audit trail of all completed RoundResult objects.
    """

    def __init__(
        self,
        model: nn.Module,
        initial_round: int = 0,
        version_prefix: str = "global-v",
        min_clients_for_aggregation: int = 1,
        verifier: ZKPVerifierProtocol | None = None,
        eval_loader: DataLoader | None = None,
        criterion: nn.Module | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if initial_round < 0:
            raise ValueError(f"initial_round must be >= 0, got {initial_round}.")
        if min_clients_for_aggregation < 1:
            raise ValueError("min_clients_for_aggregation must be >= 1.")

        self.model = model
        self.current_round = initial_round
        self.version_prefix = version_prefix
        self.model_version = f"{version_prefix}{initial_round}"
        self.min_clients_for_aggregation = min_clients_for_aggregation
        self.verifier = verifier
        self.eval_loader = eval_loader
        self.criterion = criterion if criterion is not None else nn.CrossEntropyLoss()
        self.device = torch.device(device)
        self.history: list[RoundResult] = []

        self.model.to(self.device)

    def get_global_parameters(self) -> dict[str, torch.Tensor]:
        """Retrieve current global parameters detached on CPU."""
        return OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in self.model.state_dict().items()
        )

    def set_global_parameters(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Directly update global model parameters."""
        self.model.load_state_dict(state_dict, strict=True)

    def evaluate_global_model(self) -> dict[str, float]:
        """Evaluate current global model on server eval_loader if available."""
        if self.eval_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        with torch.no_grad():
            for x_batch, y_batch in self.eval_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                logits = self.model(x_batch)
                loss = self.criterion(logits, y_batch)

                batch_size = y_batch.size(0)
                total_loss += loss.item() * batch_size
                preds = logits.argmax(dim=-1)
                correct += (preds == y_batch).sum().item()
                total_samples += batch_size

        if total_samples == 0:
            return {"loss": 0.0, "accuracy": 0.0}

        return {
            "loss": total_loss / total_samples,
            "accuracy": correct / total_samples,
        }

    def process_round(self, updates: list[ClientUpdate]) -> RoundResult:
        """Process one federated round over received client updates.

        1. Structural & model version validation.
        2. ZKP proof verification (if verifier is attached).
        3. Filter accepted vs rejected updates.
        4. Check quorum (min_clients_for_aggregation).
        5. Aggregate accepted updates with FedAvg.
        6. Update global model and advance round.

        Args:
            updates: Candidate updates submitted by clients.

        Returns:
            RoundResult detailing accepted, rejected, metrics, and round status.
        """
        ref_params = self.get_global_parameters()
        version_before = self.model_version
        accepted_updates: list[ClientUpdate] = []
        accepted_clients: list[str] = []
        rejected_clients: dict[str, str] = {}

        # 1 & 2: Step-by-step validation of each client update
        for update in updates:
            cid = update.client_id

            # Step 1: Structural & version validation
            val_res = validate_client_update(
                update=update,
                expected_version=self.model_version,
                expected_round=self.current_round,
                reference_state_dict=ref_params,
            )
            if not val_res.is_valid:
                reason = val_res.reason or "Structural validation failed."
                logger.warning(
                    "Update rejected from client '%s': %s", cid, reason
                )
                rejected_clients[cid] = reason
                continue

            # Step 2: ZKP verification
            if self.verifier is not None:
                is_proof_valid = self.verifier.verify_proof(
                    update.proof_path, client_id=cid
                )
                if not is_proof_valid:
                    reason = f"ZKP verification failed for client '{cid}'."
                    logger.warning(reason)
                    rejected_clients[cid] = reason
                    continue

            # Accepted
            accepted_updates.append(update)
            accepted_clients.append(cid)

        # 3. Check quorum
        if len(accepted_updates) < self.min_clients_for_aggregation:
            logger.warning(
                "Round %d: Insufficient accepted updates (%d < %d required). "
                "Skipping aggregation.",
                self.current_round,
                len(accepted_updates),
                self.min_clients_for_aggregation,
            )
            result = RoundResult(
                round_id=self.current_round,
                model_version_before=version_before,
                model_version_after=version_before,
                accepted_clients=accepted_clients,
                rejected_clients=rejected_clients,
                num_accepted_samples=sum(u.num_samples for u in accepted_updates),
                server_eval_metrics=self.evaluate_global_model(),
                aggregation_performed=False,
            )
            self.history.append(result)
            return result

        # 4. FedAvg aggregation
        new_params = fed_avg(accepted_updates, reference_state_dict=ref_params)
        self.set_global_parameters(new_params)

        # 5. Evaluate newly updated global model
        eval_metrics = self.evaluate_global_model()

        # 6. Advance round and version
        self.current_round += 1
        self.model_version = f"{self.version_prefix}{self.current_round}"

        result = RoundResult(
            round_id=self.current_round - 1,
            model_version_before=version_before,
            model_version_after=self.model_version,
            accepted_clients=accepted_clients,
            rejected_clients=rejected_clients,
            num_accepted_samples=sum(u.num_samples for u in accepted_updates),
            server_eval_metrics=eval_metrics,
            aggregation_performed=True,
        )
        self.history.append(result)
        return result
