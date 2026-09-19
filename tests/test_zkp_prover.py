"""Unit tests for ZKP Prover with ezkl pipeline."""

import json
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from src.zkp.config import ZKPConfig
from src.zkp.prover import ZKPProver


class SimpleTestModel(nn.Module):
    """Compact model for fast cryptographic circuit testing."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


def test_zkp_prover_initialization(tmp_path):
    """Verify prover initialization and path configuration."""
    prover = ZKPProver(artifacts_dir=tmp_path / "artifacts")
    assert prover.paths.base_dir.exists()
    assert prover._is_setup is False


def test_zkp_prover_format_input_data(tmp_path):
    """Verify input data formatting generates valid JSON for ezkl."""
    prover = ZKPProver(artifacts_dir=tmp_path / "artifacts")
    input_shape = (1, 4)

    # Tensor input
    x_tensor = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    json_path = prover.format_input_data(x_tensor, input_shape)

    assert json_path.exists()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "input_data" in data
    assert data["input_data"] == [[1.0, 2.0, 3.0, 4.0]]


def test_zkp_prover_full_pipeline(tmp_path):
    """Verify full ezkl pipeline: setup -> gen_witness -> prove."""
    model = SimpleTestModel()
    input_shape = (1, 4)

    prover = ZKPProver(
        artifacts_dir=tmp_path / "zkp_test_run",
        config=ZKPConfig(scale=7, tolerance=1),
    )

    proof_path = prover.generate_proof(
        model=model,
        client_id="test-client-1",
        round_id=1,
        witness_data=torch.tensor([[0.5, -0.5, 1.0, -1.0]]),
        input_shape=input_shape,
    )

    assert proof_path.exists()
    assert proof_path.stat().st_size > 0
    assert prover._is_setup is True
