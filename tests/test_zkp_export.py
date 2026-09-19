"""Unit tests for ZKP configuration and ONNX model export."""

from pathlib import Path
import pytest
import torch

from src.zkp.config import ZKPArtifactPaths, ZKPConfig
from src.zkp.export_onnx import export_model_to_onnx, verify_onnx_model
from tests.mocks import MockModel, MOCK_FEAT_DIM, MOCK_SEQ_LEN


def test_zkp_artifact_paths(tmp_path):
    """Verify artifact path properties are anchored to base_dir."""
    paths = ZKPArtifactPaths(base_dir=tmp_path / "zkp_artifacts", model_name="nids_model")

    assert paths.base_dir.exists()
    assert paths.onnx_path == tmp_path / "zkp_artifacts" / "nids_model.onnx"
    assert paths.settings_path == tmp_path / "zkp_artifacts" / "settings.json"
    assert paths.compiled_circuit_path == tmp_path / "zkp_artifacts" / "circuit.compiled"
    assert paths.pk_path == tmp_path / "zkp_artifacts" / "key.pk"
    assert paths.vk_path == tmp_path / "zkp_artifacts" / "key.vk"
    assert paths.srs_path == tmp_path / "zkp_artifacts" / "kzg.srs"
    assert paths.witness_path == tmp_path / "zkp_artifacts" / "witness.json"
    assert paths.proof_path == tmp_path / "zkp_artifacts" / "proof.json"


def test_zkp_config_defaults():
    """Verify cryptographic default parameters."""
    cfg = ZKPConfig()
    assert cfg.input_visibility == "private"
    assert cfg.param_visibility == "private"
    assert cfg.output_visibility == "public"
    assert cfg.logrows >= 10
    assert cfg.scale >= 4


def test_export_model_to_onnx_success(tmp_path):
    """Verify exporting MockModel produces a valid, verified ONNX file."""
    model = MockModel(feature_dim=MOCK_FEAT_DIM)
    out_file = tmp_path / "models" / "mock_model.onnx"
    input_shape = (1, MOCK_SEQ_LEN, MOCK_FEAT_DIM)

    exported_path = export_model_to_onnx(
        model=model,
        input_shape=input_shape,
        output_path=out_file,
    )

    assert exported_path.exists()
    assert exported_path == out_file
    assert verify_onnx_model(exported_path) is True


def test_export_model_invalid_shape(tmp_path):
    """Verify invalid input shapes raise ValueError."""
    model = MockModel()
    out_file = tmp_path / "test.onnx"

    with pytest.raises(ValueError, match="input_shape must be a non-empty tuple of positive integers"):
        export_model_to_onnx(model, (), out_file)

    with pytest.raises(ValueError, match="positive integers"):
        export_model_to_onnx(model, (1, -5, 41), out_file)


def test_verify_onnx_non_existent():
    """Verify checking a non-existent ONNX file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="ONNX model file not found"):
        verify_onnx_model(Path("non_existent_model_12345.onnx"))
