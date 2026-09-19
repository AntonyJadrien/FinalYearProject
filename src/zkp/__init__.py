"""
Zero-Knowledge Proofs (ZKP) module for federated learning intrusion detection.

Provides cryptographic verification of client computation using ezkl:
- config: ZKPArtifactPaths and ZKPConfig
- export_onnx: controlled PyTorch-to-ONNX export and verification
- prover: end-to-end ezkl circuit compilation, setup, and proof generation
- verifier: proof verification and rejection logic
"""

from src.zkp.config import ZKPArtifactPaths, ZKPConfig
from src.zkp.export_onnx import export_model_to_onnx, verify_onnx_model

__all__ = [
    "ZKPArtifactPaths",
    "ZKPConfig",
    "export_model_to_onnx",
    "verify_onnx_model",
]
