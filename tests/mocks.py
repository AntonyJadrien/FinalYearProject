"""
Test mocks for the Federated Learning + ZKP module.

These mocks implement the agreed interface contracts so that the FL and ZKP
modules can be developed and tested independently of Person 2 (model) and
Person 3 (data/preprocessing).

MockModel:
    A trivial nn.Module that satisfies the model interface contract:
        model(x) → logits [B, num_classes]
        model.state_dict() → OrderedDict
        model.load_state_dict(state_dict)

MockDataset:
    A synthetic torch Dataset that produces tensors of the agreed shape:
        x: [sequence_length, feature_dim]
        y: int in {0, 1, 2, 3, 4}

MockZKPVerifier:
    A configurable verifier stand-in for testing the FL server's
    accept/reject logic without running the real ezkl pipeline.

IMPORTANT:
    These mocks use placeholder dimensions. When Person 2 and Person 3
    finalise their implementations, only the dimension constants here need
    to change — the FL code itself is dimension-agnostic.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Placeholder dimensions — will be replaced by agreed project config
# ---------------------------------------------------------------------------
MOCK_SEQ_LEN = 10
MOCK_FEAT_DIM = 41
MOCK_NUM_CLASSES = 5


# ---------------------------------------------------------------------------
# MockModel
# ---------------------------------------------------------------------------
class MockModel(nn.Module):
    """Minimal model satisfying the Person 2 interface contract.

    Architecture:
        Linear(feature_dim → num_classes)  — one layer, no sequence processing.

    This is intentionally trivial.  The FL module only cares about:
        forward(x) → logits
        state_dict() / load_state_dict()
    """

    def __init__(
        self,
        feature_dim: int = MOCK_FEAT_DIM,
        num_classes: int = MOCK_NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape [batch_size, seq_len, feature_dim].

        Returns:
            Logits of shape [batch_size, num_classes].
        """
        # Take the last time-step (mimics what a real sequence model would
        # ultimately reduce to before the classifier head).
        last_step = x[:, -1, :]  # [B, feature_dim]
        return self.fc(last_step)  # [B, num_classes]


# ---------------------------------------------------------------------------
# MockDataset
# ---------------------------------------------------------------------------
class MockDataset(Dataset):
    """Synthetic dataset satisfying the Person 3 interface contract.

    Each sample is:
        x: Tensor[seq_len, feat_dim]  — random uniform [0, 1]
        y: int in {0, ..., num_classes - 1} — random label

    Args:
        num_samples:  Number of samples to generate.
        seq_len:      Sequence length (time steps).
        feat_dim:     Feature dimension per time step.
        num_classes:  Number of classification targets.
        seed:         Random seed for reproducibility.
    """

    def __init__(
        self,
        num_samples: int = 100,
        seq_len: int = MOCK_SEQ_LEN,
        feat_dim: int = MOCK_FEAT_DIM,
        num_classes: int = MOCK_NUM_CLASSES,
        seed: int = 42,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.x = torch.rand(num_samples, seq_len, feat_dim, generator=gen)
        self.y = torch.randint(
            0, num_classes, (num_samples,), generator=gen
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


# ---------------------------------------------------------------------------
# MockZKPVerifier
# ---------------------------------------------------------------------------
class MockZKPVerifier:
    """Configurable ZKP verifier for testing the FL server's accept/reject
    logic without running the real ezkl pipeline.

    Args:
        default_result: The boolean value that ``verify_proof`` returns
                        by default.
        fail_clients:   Optional set of client_ids for which verification
                        should fail. Overrides ``default_result``.
    """

    def __init__(
        self,
        default_result: bool = True,
        fail_clients: set[str] | None = None,
    ) -> None:
        self.default_result = default_result
        self.fail_clients: set[str] = fail_clients or set()
        self.call_log: list[dict] = []

    def verify_proof(
        self,
        proof_path: Path | None,
        client_id: str = "",
    ) -> bool:
        """Verify a ZKP proof (mock implementation).

        Args:
            proof_path: Path to the proof file (ignored in mock).
            client_id:  ID of the client that generated the proof.

        Returns:
            True if the proof is considered valid, False otherwise.
        """
        result = (
            False
            if client_id in self.fail_clients
            else self.default_result
        )
        self.call_log.append(
            {"client_id": client_id, "proof_path": proof_path, "result": result}
        )
        return result


# ---------------------------------------------------------------------------
# Helper: create a DataLoader from MockDataset
# ---------------------------------------------------------------------------
def create_mock_dataloader(
    num_samples: int = 100,
    batch_size: int = 16,
    seq_len: int = MOCK_SEQ_LEN,
    feat_dim: int = MOCK_FEAT_DIM,
    num_classes: int = MOCK_NUM_CLASSES,
    seed: int = 42,
    shuffle: bool = True,
) -> DataLoader:
    """Create a DataLoader wrapping a MockDataset.

    Convenience function for tests that need a ready-to-use loader.
    """
    dataset = MockDataset(
        num_samples=num_samples,
        seq_len=seq_len,
        feat_dim=feat_dim,
        num_classes=num_classes,
        seed=seed,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
