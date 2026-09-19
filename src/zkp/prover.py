"""
ZKP Prover implementation wrapping the ezkl cryptographic circuit pipeline.

Responsibilities:
1. Export model to ONNX with agreed input dimensions.
2. Compile Halo2 circuit settings and bytecode via ezkl.
3. Manage KZG SRS generation and CRS setup (pk / vk generation).
4. Generate cryptographic witness from private client inputs.
5. Produce zero-knowledge proofs demonstrating that the model execution
   satisfied the defined circuit constraints.

Includes automatic Windows HOME environment variable resolution to prevent
the known ezkl Rust panic: called `Result::unwrap()` on an `Err` value: NotPresent.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any
import ezkl
import torch
import torch.nn as nn

from src.zkp.config import ZKPArtifactPaths, ZKPConfig
from src.zkp.export_onnx import export_model_to_onnx

# Ensure HOME is defined on Windows for ezkl's internal file resolution
if "HOME" not in os.environ:
    os.environ["HOME"] = os.environ.get("USERPROFILE", str(Path.home()))

logger = logging.getLogger(__name__)


@dataclass
class ProofResult:
    """Encapsulates the cryptographic outcome of a ZKP proof generation pass."""

    proof_path: Path
    settings_path: Path
    vk_path: Path
    srs_path: Path
    success: bool
    error: str | None = None


class ZKPProver:
    """Client-side Zero-Knowledge Prover using ezkl.

    Attributes:
        paths: ZKPArtifactPaths managing files for the circuit.
        config: ZKPConfig circuit parameters.
    """

    def __init__(
        self,
        artifacts_dir: Path | str,
        config: ZKPConfig | None = None,
        model_name: str = "nids_circuit",
    ) -> None:
        self.paths = ZKPArtifactPaths(base_dir=Path(artifacts_dir), model_name=model_name)
        self.config = config if config is not None else ZKPConfig()
        self._is_setup = False

    def setup_circuit(
        self,
        model: nn.Module,
        input_shape: tuple[int, ...],
    ) -> None:
        """Execute one-time circuit compilation and cryptographic setup (SRS + pk/vk).

        Args:
            model: PyTorch model template to prove.
            input_shape: Shape of inputs (e.g. (1, seq_len, feat_dim)).
        """
        logger.info("Exporting ONNX model for ZKP circuit setup...")
        export_model_to_onnx(
            model=model,
            input_shape=input_shape,
            output_path=self.paths.onnx_path,
            opset_version=14,
        )

        logger.info("Generating ezkl circuit settings...")
        run_args = ezkl.PyRunArgs()
        run_args.input_visibility = self.config.input_visibility
        run_args.param_visibility = self.config.param_visibility
        run_args.output_visibility = self.config.output_visibility
        run_args.input_scale = self.config.scale
        run_args.param_scale = self.config.scale
        run_args.variables = [("batch_size", input_shape[0])]

        ezkl.gen_settings(
            str(self.paths.onnx_path),
            str(self.paths.settings_path),
            py_run_args=run_args,
        )

        logger.info("Compiling circuit bytecode...")
        ezkl.compile_circuit(
            str(self.paths.onnx_path),
            str(self.paths.compiled_circuit_path),
            str(self.paths.settings_path),
        )

        # Retrieve calibrated logrows
        with open(self.paths.settings_path, "r", encoding="utf-8") as f:
            settings_json = json.load(f)
        logrows = settings_json.get("run_args", {}).get("logrows", self.config.logrows)

        # Generate SRS if not already present
        if not self.paths.srs_path.exists():
            logger.info("Generating KZG SRS with logrows %d...", logrows)
            ezkl.gen_srs(str(self.paths.srs_path), logrows)

        logger.info("Running ezkl cryptographic setup (generating pk and vk)...")
        ezkl.setup(
            model=str(self.paths.compiled_circuit_path),
            vk_path=str(self.paths.vk_path),
            pk_path=str(self.paths.pk_path),
            srs_path=str(self.paths.srs_path),
        )

        self._is_setup = True
        logger.info("ZKP circuit setup complete.")

    def format_input_data(
        self,
        witness_data: Any | None,
        input_shape: tuple[int, ...],
    ) -> Path:
        """Write witness input data formatted for ezkl ingestion."""
        if witness_data is None:
            tensor = torch.randn(*input_shape)
        elif isinstance(witness_data, torch.Tensor):
            tensor = witness_data
        elif isinstance(witness_data, (list, tuple)):
            tensor = torch.tensor(witness_data, dtype=torch.float32)
        else:
            tensor = torch.randn(*input_shape)

        data_dict = {"input_data": [tensor.flatten().tolist()]}
        with open(self.paths.input_data_path, "w", encoding="utf-8") as f:
            json.dump(data_dict, f)

        return self.paths.input_data_path

    def generate_proof(
        self,
        model: nn.Module,
        client_id: str,
        round_id: int,
        witness_data: Any | None = None,
        input_shape: tuple[int, ...] = (1, 4),
    ) -> Path:
        """Generate a zero-knowledge proof for the model computation on private witness data.

        Args:
            model: Current client model with updated weights.
            client_id: Identifier of the client generating the proof.
            round_id: Current federated round.
            witness_data: Input samples used to generate the witness.
            input_shape: Shape of the input tensor.

        Returns:
            Path to the newly generated proof file.
        """
        if not self._is_setup:
            self.setup_circuit(model, input_shape)

        # 1. Format private input witness data
        self.format_input_data(witness_data, input_shape)

        # 2. Generate witness
        ezkl.gen_witness(
            str(self.paths.input_data_path),
            str(self.paths.compiled_circuit_path),
            str(self.paths.witness_path),
        )

        # 3. Create client-specific proof path
        proof_path = self.paths.base_dir / f"proof_{client_id}_r{round_id}.json"

        # 4. Generate proof using proving key
        ezkl.prove(
            witness=str(self.paths.witness_path),
            model=str(self.paths.compiled_circuit_path),
            pk_path=str(self.paths.pk_path),
            proof_path=str(proof_path),
            srs_path=str(self.paths.srs_path),
        )

        logger.info(
            "Successfully generated ZKP proof for client '%s' round %d at %s",
            client_id,
            round_id,
            proof_path,
        )
        return proof_path
