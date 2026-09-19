"""
ZKP Configuration and Artifact Path management for the ezkl toolchain.

Centralizes paths and cryptographic circuit parameters for the ZKP pipeline:
    PyTorch Model -> ONNX -> Settings -> Compiled Circuit -> Witness -> Proof -> Verification
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ZKPArtifactPaths:
    """Manages filesystem paths for all intermediate and final ZKP cryptographic artifacts.

    All paths are anchored to a base output directory.
    """

    base_dir: Path
    model_name: str = "model"

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def onnx_path(self) -> Path:
        """Path to the exported ONNX model."""
        return self.base_dir / f"{self.model_name}.onnx"

    @property
    def settings_path(self) -> Path:
        """Path to ezkl circuit settings JSON."""
        return self.base_dir / "settings.json"

    @property
    def compiled_circuit_path(self) -> Path:
        """Path to ezkl compiled circuit bytecode."""
        return self.base_dir / "circuit.compiled"

    @property
    def pk_path(self) -> Path:
        """Path to prover key (pk)."""
        return self.base_dir / "key.pk"

    @property
    def vk_path(self) -> Path:
        """Path to verifier key (vk)."""
        return self.base_dir / "key.vk"

    @property
    def srs_path(self) -> Path:
        """Path to Structured Reference String (SRS)."""
        return self.base_dir / "kzg.srs"

    @property
    def witness_path(self) -> Path:
        """Path to witness JSON."""
        return self.base_dir / "witness.json"

    @property
    def proof_path(self) -> Path:
        """Path to the generated cryptographic proof."""
        return self.base_dir / "proof.json"

    @property
    def input_data_path(self) -> Path:
        """Path to input data JSON formatted for ezkl witness generation."""
        return self.base_dir / "input.json"


@dataclass
class ZKPConfig:
    """Cryptographic and circuit compilation configuration parameters.

    Attributes:
        input_visibility: Visibility of inputs ('private', 'public', or 'fixed').
        param_visibility: Visibility of model weights ('private', 'public', or 'fixed').
        output_visibility: Visibility of outputs ('public' or 'private').
        logrows: Log2 of the number of rows in the Halo2 proving table (e.g. 10..18).
        scale: Fixed-point arithmetic scaling factor (e.g. 7 represents 2^7).
        tolerance: Lookup safety margin / error tolerance.
    """

    input_visibility: str = "private"
    param_visibility: str = "private"
    output_visibility: str = "public"
    logrows: int = 12
    scale: int = 7
    tolerance: int = 1
