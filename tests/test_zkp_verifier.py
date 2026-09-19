"""Unit tests for ZKP Verifier with ezkl."""

import json
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from src.zkp.config import ZKPConfig
from src.zkp.prover import ZKPProver
from src.zkp.verifier import ZKPVerifier


class SimpleTestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


def test_verifier_initialization_missing_files(tmp_path):
    """Verify initialization checks for file existence."""
    with pytest.raises(FileNotFoundError, match="settings file not found"):
        ZKPVerifier(
            settings_path=tmp_path / "missing_settings.json",
            vk_path=tmp_path / "missing_key.vk",
            srs_path=tmp_path / "missing_kzg.srs",
        )


def test_verifier_handles_missing_or_none_proof(tmp_path):
    """Verify missing or None proof path returns False instead of crashing."""
    # Create dummy files
    settings = tmp_path / "settings.json"
    vk = tmp_path / "key.vk"
    srs = tmp_path / "kzg.srs"
    settings.write_text("{}", encoding="utf-8")
    vk.write_text("{}", encoding="utf-8")
    srs.write_text("{}", encoding="utf-8")

    verifier = ZKPVerifier(settings_path=settings, vk_path=vk, srs_path=srs)

    assert verifier.verify_proof(None, client_id="c1") is False
    assert verifier.verify_proof(tmp_path / "non_existent.json", client_id="c1") is False


def test_verifier_end_to_end_valid_and_tampered_proof(tmp_path):
    """Verify that a valid proof passes, and a tampered proof is rejected."""
    model = SimpleTestModel()
    input_shape = (1, 4)

    prover = ZKPProver(
        artifacts_dir=tmp_path / "zkp_e2e",
        config=ZKPConfig(scale=7, tolerance=1),
    )

    proof_path = prover.generate_proof(
        model=model,
        client_id="client-valid",
        round_id=1,
        witness_data=torch.tensor([[0.2, 0.4, 0.6, 0.8]]),
        input_shape=input_shape,
    )

    verifier = ZKPVerifier(
        settings_path=prover.paths.settings_path,
        vk_path=prover.paths.vk_path,
        srs_path=prover.paths.srs_path,
    )

    # 1. Valid proof verification must return True
    assert verifier.verify_proof(proof_path, client_id="client-valid") is True

    # 2. Tampered proof verification must return False
    tampered_proof_path = tmp_path / "zkp_e2e" / "proof_tampered.json"
    with open(proof_path, "r", encoding="utf-8") as f:
        proof_content = json.load(f)

    # Corrupt proof payload
    if "proof" in proof_content:
        proof_content["proof"] = [0] * len(proof_content["proof"])
    else:
        proof_content["tampered"] = True

    with open(tampered_proof_path, "w", encoding="utf-8") as f:
        json.dump(proof_content, f)

    assert verifier.verify_proof(tampered_proof_path, client_id="client-tampered") is False
