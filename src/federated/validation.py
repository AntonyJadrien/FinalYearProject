"""
Model and update validation logic for Federated Learning.

Ensures that all client updates received by the federated server satisfy:
1. Expected model version matching the current global model.
2. Expected federated round ID matching the current round.
3. Complete parameter structural compatibility with the reference model:
   - No missing parameter keys.
   - No unexpected/extra parameter keys.
   - Exact tensor shape match for every parameter.
4. Numerical integrity:
   - No NaN (Not-a-Number) values in parameter tensors.
   - No Inf (Infinity) values in parameter tensors.

Any update failing these checks is rejected before reaching ZKP verification
or FedAvg aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from src.federated.client_update import ClientUpdate


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a client update against server expectations.

    Attributes:
        is_valid: True if all criteria passed, False otherwise.
        reason: Explanation of the failure if is_valid is False; None if valid.
    """

    is_valid: bool
    reason: str | None = None

    @classmethod
    def success(cls) -> ValidationResult:
        """Convenience constructor for successful validation."""
        return cls(is_valid=True, reason=None)

    @classmethod
    def failure(cls, reason: str) -> ValidationResult:
        """Convenience constructor for failed validation."""
        return cls(is_valid=False, reason=reason)


def validate_model_version(
    update: ClientUpdate, expected_version: str
) -> ValidationResult:
    """Validate that the client update trained on the expected global model version.

    Args:
        update: The client update to check.
        expected_version: Current global model version (e.g. 'global-v1').

    Returns:
        ValidationResult indicating success or failure with descriptive reason.
    """
    if update.model_version != expected_version:
        return ValidationResult.failure(
            f"Model version mismatch for client '{update.client_id}': "
            f"expected '{expected_version}', got '{update.model_version}'."
        )
    return ValidationResult.success()


def validate_round_id(
    update: ClientUpdate, expected_round: int
) -> ValidationResult:
    """Validate that the client update corresponds to the current round.

    Args:
        update: The client update to check.
        expected_round: Current server round ID.

    Returns:
        ValidationResult indicating success or failure with descriptive reason.
    """
    if update.round_id != expected_round:
        return ValidationResult.failure(
            f"Round ID mismatch for client '{update.client_id}': "
            f"expected {expected_round}, got {update.round_id}."
        )
    return ValidationResult.success()


def validate_state_dict_structure(
    candidate_state_dict: dict[str, Any],
    reference_state_dict: dict[str, Any],
    client_id: str = "unknown",
) -> ValidationResult:
    """Validate that candidate_state_dict is structurally identical to reference_state_dict.

    Checks:
    - Missing keys (in reference but not in candidate)
    - Unexpected keys (in candidate but not in reference)
    - Tensor type and exact shape match for all parameters
    - Numerical integrity (no NaN or Inf values)

    Args:
        candidate_state_dict: The candidate model parameters to validate.
        reference_state_dict: The reference global model state_dict.
        client_id: Identifier of the client for diagnostic error messages.

    Returns:
        ValidationResult indicating success or specific structural failure.
    """
    if not isinstance(candidate_state_dict, dict) or len(candidate_state_dict) == 0:
        return ValidationResult.failure(
            f"State dict from client '{client_id}' is empty or invalid."
        )

    ref_keys = set(reference_state_dict.keys())
    cand_keys = set(candidate_state_dict.keys())

    missing_keys = sorted(ref_keys - cand_keys)
    if missing_keys:
        return ValidationResult.failure(
            f"Client '{client_id}' state_dict is missing parameters: {missing_keys}."
        )

    unexpected_keys = sorted(cand_keys - ref_keys)
    if unexpected_keys:
        return ValidationResult.failure(
            f"Client '{client_id}' state_dict contains unexpected parameters: {unexpected_keys}."
        )

    for key in ref_keys:
        ref_val = reference_state_dict[key]
        cand_val = candidate_state_dict[key]

        if not isinstance(cand_val, torch.Tensor):
            return ValidationResult.failure(
                f"Parameter '{key}' from client '{client_id}' is not a torch.Tensor "
                f"(got {type(cand_val).__name__})."
            )

        if cand_val.shape != ref_val.shape:
            return ValidationResult.failure(
                f"Shape mismatch for parameter '{key}' from client '{client_id}': "
                f"expected {tuple(ref_val.shape)}, got {tuple(cand_val.shape)}."
            )

        # Numerical sanity check
        if torch.isnan(cand_val).any():
            return ValidationResult.failure(
                f"Parameter '{key}' from client '{client_id}' contains NaN values."
            )

        if torch.isinf(cand_val).any():
            return ValidationResult.failure(
                f"Parameter '{key}' from client '{client_id}' contains Inf values."
            )

    return ValidationResult.success()


def validate_client_update(
    update: ClientUpdate,
    expected_version: str,
    expected_round: int,
    reference_state_dict: dict[str, Any],
) -> ValidationResult:
    """Execute all validation checks on a client update.

    Checks are executed in logical short-circuiting order:
    1. Model version match
    2. Round ID match
    3. Structural & numerical state_dict compatibility

    Args:
        update: The client update under inspection.
        expected_version: Expected model version string.
        expected_round: Expected round ID.
        reference_state_dict: Global model state dict for structural comparison.

    Returns:
        ValidationResult indicating whether the update is accepted or rejected.
    """
    ver_res = validate_model_version(update, expected_version)
    if not ver_res.is_valid:
        return ver_res

    round_res = validate_round_id(update, expected_round)
    if not round_res.is_valid:
        return round_res

    struct_res = validate_state_dict_structure(
        update.state_dict, reference_state_dict, client_id=update.client_id
    )
    if not struct_res.is_valid:
        return struct_res

    return ValidationResult.success()
