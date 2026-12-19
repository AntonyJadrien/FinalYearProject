"""
Federated client abstraction.

Represents an individual client node participating in federated learning:

1. Receives global model parameters from the server.
2. Loads parameters into the local model.
3. Conducts local training on its private DataLoader.
4. Generates an optional ZKP proof of training/inference computation.
5. Produces a validated, immutable ClientUpdate for the server.

Design constraints:
- Completely decoupled from specific model architecture (any nn.Module).
- Completely decoupled from specific data preprocessing (any DataLoader).
- Pluggable ZKP prover interface (can train with or without ZKP).
- Supports optional class-weighted loss for imbalanced classification.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.federated.client_update import ClientUpdate


@runtime_checkable
class ZKPProverProtocol(Protocol):
    """Protocol defining the ZKP prover interface consumed by FederatedClient."""

    def generate_proof(
        self,
        model: nn.Module,
        client_id: str,
        round_id: int,
        witness_data: Any | None = None,
    ) -> Path | None:
        """Generate a ZKP proof and return the proof file path."""
        ...


class FederatedClient:
    """Federated Learning client node.

    Attributes:
        client_id: Unique string identifying this client.
        model: Trainable PyTorch neural network satisfying the model contract.
        train_loader: DataLoader yielding local training batches (x, y).
        val_loader: Optional DataLoader for local validation evaluation.
        epochs: Number of local training epochs per federated round.
        lr: Learning rate for local optimizer.
        optimizer_cls: PyTorch optimizer class (defaults to Adam).
        criterion: Loss function. If not supplied, CrossEntropyLoss is used.
        class_weights: Optional class weights for imbalanced classification.
        device: Device to train on ('cpu' or 'cuda').
        prover: Optional ZKP prover adhering to ZKPProverProtocol.
    """

    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 1,
        lr: float = 1e-3,
        optimizer_cls: type[torch.optim.Optimizer] = torch.optim.Adam,
        criterion: nn.Module | None = None,
        class_weights: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
        prover: ZKPProverProtocol | None = None,
    ) -> None:

        if not client_id:
            raise ValueError("client_id must be a non-empty string.")

        if epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {epochs}.")

        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr}.")

        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.lr = lr
        self.optimizer_cls = optimizer_cls
        self.device = torch.device(device)
        self.prover = prover

        # ----------------------------------------------------
        # Loss configuration
        # ----------------------------------------------------

        if class_weights is not None:

            if class_weights.ndim != 1:
                raise ValueError(
                    "class_weights must be a 1-dimensional tensor."
                )

            if torch.any(class_weights < 0):
                raise ValueError(
                    "class_weights must contain only non-negative values."
                )

            if torch.all(class_weights == 0):
                raise ValueError(
                    "class_weights cannot be all zero."
                )

            class_weights = class_weights.to(
                dtype=torch.float32,
                device=self.device,
            )

        self.class_weights = class_weights

        # ----------------------------------------------------
        # Use explicitly supplied criterion if provided.
        # Otherwise create CrossEntropyLoss with optional
        # class weights.
        # ----------------------------------------------------

        if criterion is not None:

            self.criterion = criterion

        else:

            self.criterion = nn.CrossEntropyLoss(
                weight=self.class_weights
            )

        self.model.to(self.device)

        # Make sure the criterion is also on the correct device.
        self.criterion.to(self.device)

    def set_parameters(
        self,
        state_dict: dict[str, torch.Tensor],
    ) -> None:
        """Load global parameters into the local model.

        Args:
            state_dict: Global model state dictionary.
        """

        self.model.load_state_dict(
            state_dict,
            strict=True,
        )

    def get_parameters(
        self,
    ) -> dict[str, torch.Tensor]:
        """Retrieve current local model parameters detached from graph.

        Returns:
            Dictionary of detached parameter tensors on CPU.
        """

        return OrderedDict(
            (
                k,
                v.detach().cpu().clone(),
            )
            for k, v in self.model.state_dict().items()
        )

    def train_epoch(
        self,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float, float]:
        """Execute one local training epoch.

        Returns:
            Tuple of (epoch_loss, epoch_accuracy).
        """

        self.model.train()

        total_loss = 0.0
        correct = 0
        total_samples = 0

        for x_batch, y_batch in self.train_loader:

            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            optimizer.zero_grad()

            logits = self.model(x_batch)

            # ------------------------------------------------
            # Weighted / normal loss
            # ------------------------------------------------

            loss = self.criterion(
                logits,
                y_batch,
            )

            # ------------------------------------------------
            # Backpropagation
            # ------------------------------------------------

            loss.backward()

            optimizer.step()

            # ------------------------------------------------
            # Metrics
            # ------------------------------------------------

            batch_size = y_batch.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            preds = logits.argmax(dim=-1)

            correct += (
                preds == y_batch
            ).sum().item()

            total_samples += batch_size

        if total_samples == 0:
            return 0.0, 0.0

        avg_loss = (
            total_loss / total_samples
        )

        accuracy = (
            correct / total_samples
        )

        return avg_loss, accuracy

    def fit(
        self,
        global_parameters: dict[str, torch.Tensor],
        round_id: int,
        model_version: str,
        witness_data: Any | None = None,
    ) -> ClientUpdate:
        """Execute local training round and produce a ClientUpdate.

        1. Synchronizes local model with global_parameters.
        2. Trains for self.epochs.
        3. Optionally generates a ZKP proof.
        4. Bundles updated state, sample count, metrics,
           and proof path.
        """

        # ====================================================
        # 1. Synchronize global model
        # ====================================================

        self.set_parameters(
            global_parameters
        )

        # ====================================================
        # 2. Local optimization
        # ====================================================

        optimizer = self.optimizer_cls(
            self.model.parameters(),
            lr=self.lr,
        )

        last_loss = 0.0
        last_acc = 0.0

        for _ in range(self.epochs):

            last_loss, last_acc = (
                self.train_epoch(optimizer)
            )

        # ====================================================
        # 3. Determine number of local samples
        # ====================================================

        if hasattr(
            self.train_loader.dataset,
            "__len__",
        ):

            num_samples = len(
                self.train_loader.dataset
            )

        else:

            num_samples = sum(
                len(batch[1])
                for batch in self.train_loader
            )

        if num_samples <= 0:

            raise ValueError(
                f"Client '{self.client_id}' "
                "local dataset contains 0 samples."
            )

        # ====================================================
        # 4. Optional ZKP proof generation
        # ====================================================

        proof_path: Path | None = None

        if self.prover is not None:

            proof_path = (
                self.prover.generate_proof(
                    model=self.model,
                    client_id=self.client_id,
                    round_id=round_id,
                    witness_data=witness_data,
                )
            )

        # ====================================================
        # 5. Extract updated parameters
        # ====================================================

        updated_state = self.get_parameters()

        # ====================================================
        # 6. Create ClientUpdate
        # ====================================================

        return ClientUpdate(
            client_id=self.client_id,
            round_id=round_id,
            model_version=model_version,
            state_dict=updated_state,
            num_samples=num_samples,
            metrics={
                "train_loss": last_loss,
                "train_accuracy": last_acc,
            },
            proof_path=proof_path,
        )

    def evaluate(
        self,
        parameters: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Evaluate model on validation loader.

        If val_loader is unavailable, training loader is used.

        Args:
            parameters:
                Optional state_dict to evaluate.

        Returns:
            Dictionary containing loss and accuracy.
        """

        if parameters is not None:

            self.set_parameters(
                parameters
            )

        loader = (
            self.val_loader
            if self.val_loader is not None
            else self.train_loader
        )

        self.model.eval()

        total_loss = 0.0
        correct = 0
        total_samples = 0

        with torch.no_grad():

            for x_batch, y_batch in loader:

                x_batch = x_batch.to(
                    self.device
                )

                y_batch = y_batch.to(
                    self.device
                )

                logits = self.model(
                    x_batch
                )

                loss = self.criterion(
                    logits,
                    y_batch,
                )

                batch_size = y_batch.size(0)

                total_loss += (
                    loss.item() * batch_size
                )

                preds = logits.argmax(
                    dim=-1
                )

                correct += (
                    preds == y_batch
                ).sum().item()

                total_samples += batch_size

        if total_samples == 0:

            return {
                "loss": 0.0,
                "accuracy": 0.0,
            }

        return {
            "loss": total_loss / total_samples,
            "accuracy": correct / total_samples,
        }
