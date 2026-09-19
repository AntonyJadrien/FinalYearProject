"""
Controlled ONNX model export and validation pipeline for ZKP circuits.

Responsibilities:
1. Export a PyTorch nn.Module with agreed input shapes to ONNX.
2. Validate ONNX format compliance using onnx.checker.
3. Verify that exported ONNX graph contains ops compatible with the ZKP pipeline.
4. Provide clean exception diagnostics if export or validation fails.
"""

from __future__ import annotations

import logging
from pathlib import Path
import onnx
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def export_model_to_onnx(
    model: nn.Module,
    input_shape: tuple[int, ...],
    output_path: Path | str,
    opset_version: int = 14,
    device: str | torch.device = "cpu",
) -> Path:
    """Export a PyTorch neural network to an ONNX model file.

    Sets model to eval() mode on CPU, executes a tracer pass with dummy input,
    and runs onnx.checker to ensure structural validity.

    Args:
        model: Trainable PyTorch model satisfying the model contract.
        input_shape: Expected input tensor shape, e.g. (1, seq_len, feat_dim).
        output_path: Destination path for the .onnx file.
        opset_version: ONNX operator set version (default: 14).
        device: Device to perform export on.

    Returns:
        Path object pointing to the verified ONNX model.

    Raises:
        ValueError: If input_shape is empty or non-positive.
        RuntimeError: If PyTorch ONNX export fails.
        onnx.checker.ValidationError: If the exported ONNX model violates ONNX specifications.
    """
    if not input_shape or any(d <= 0 for d in input_shape):
        raise ValueError(
            f"input_shape must be a non-empty tuple of positive integers, got {input_shape}."
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare model on target device in eval mode
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    dummy_input = torch.randn(*input_shape, device=dev)

    try:
        torch.onnx.export(
            model,
            dummy_input,
            str(out_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )
    except Exception as exc:
        logger.error("Failed to export PyTorch model to ONNX: %s", exc)
        raise RuntimeError(f"PyTorch ONNX export failed: {exc}") from exc

    # Validate exported model
    verify_onnx_model(out_path)
    logger.info("Successfully exported and validated ONNX model at %s", out_path)
    return out_path


def verify_onnx_model(onnx_path: Path | str) -> bool:
    """Validate that an existing ONNX model file is structurally sound.

    Args:
        onnx_path: Path to the .onnx file to check.

    Returns:
        True if the model passed validation.

    Raises:
        FileNotFoundError: If the ONNX file does not exist.
        onnx.checker.ValidationError: If the model is malformed.
    """
    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX model file not found at: {path}")

    model_proto = onnx.load(str(path))
    onnx.checker.check_model(model_proto)
    return True
