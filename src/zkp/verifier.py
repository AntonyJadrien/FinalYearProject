"""
ZKP Verifier implementation wrapping ezkl cryptographic proof verification.

Responsibilities:
1. Verify submitted client zero-knowledge proofs against:
   - The compiled circuit settings (settings.json)
   - The verification key (key.vk)
   - The Structured Reference String (kzg.srs)
2. Return a strict boolean result (True/False).
3. Provide robust error handling: corrupted, missing, or malformed proof files
   fail gracefully and return False rather than crashing the federated server.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import ezkl

# Ensure HOME is defined on Windows for ezkl's internal file resolution
if "HOME" not in os.environ:
    os.environ["HOME"] = os.environ.get("USERPROFILE", str(Path.home()))

logger = logging.getLogger(__name__)


class ZKPVerifier:
    """Cryptographic proof verifier using ezkl.

    Attributes:
        settings_path: Path to the circuit settings JSON file.
        vk_path: Path to the verification key (vk) file.
        srs_path: Path to the SRS file.
    """

    def __init__(
        self,
        settings_path: Path | str,
        vk_path: Path | str,
        srs_path: Path | str,
    ) -> None:
        self.settings_path = Path(settings_path)
        self.vk_path = Path(vk_path)
        self.srs_path = Path(srs_path)

        if not self.settings_path.exists():
            raise FileNotFoundError(
                f"ZKP settings file not found at: {self.settings_path}"
            )
        if not self.vk_path.exists():
            raise FileNotFoundError(
                f"ZKP verification key not found at: {self.vk_path}"
            )
        if not self.srs_path.exists():
            raise FileNotFoundError(
                f"ZKP SRS file not found at: {self.srs_path}"
            )

    def verify_proof(
        self,
        proof_path: Path | None,
        client_id: str = "",
    ) -> bool:
        """Verify the validity of a client's ZKP proof file.

        Args:
            proof_path: Path to the proof JSON file.
            client_id: Client identifier for logging.

        Returns:
            True if mathematically verified, False otherwise.
        """
        if proof_path is None:
            logger.warning(
                "Verification failed: No proof provided for client '%s'.", client_id
            )
            return False

        path = Path(proof_path)
        if not path.exists():
            logger.warning(
                "Verification failed: Proof file does not exist at %s for client '%s'.",
                path,
                client_id,
            )
            return False

        try:
            is_valid = ezkl.verify(
                proof_path=str(path),
                settings_path=str(self.settings_path),
                vk_path=str(self.vk_path),
                srs_path=str(self.srs_path),
            )
            if is_valid:
                logger.info("ZKP proof verified successfully for client '%s'.", client_id)
            else:
                logger.warning("ZKP proof rejected (invalid) for client '%s'.", client_id)
            return bool(is_valid)

        except Exception as exc:
            logger.error(
                "ZKP verification encountered an error for client '%s': %s",
                client_id,
                exc,
            )
            return False
