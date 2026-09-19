"""
Federated Averaging (FedAvg) aggregation implementation.

Implements the standard McMahan et al. (2017) weighted parameter aggregation:
    w_{global} = \\sum_{k=1}^K \\frac{n_k}{N} w_k
where:
    n_k = number of training samples used by client k
    N   = total training samples across all participating clients (\\sum n_k)
    w_k = parameter state_dict of client k

Design constraints:
- Completely model-agnostic: operates strictly on state_dict mappings.
- Validates structural compatibility across all updates before performing any math.
- Rejects incompatible, empty, or mismatched updates rather than silently corrupting weights.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any
import torch

from src.federated.client_update import ClientUpdate
from src.federated.validation import validate_state_dict_structure


def fed_avg(
    updates: list[ClientUpdate],
    reference_state_dict: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Perform sample-weighted Federated Averaging across valid client updates.

    Args:
        updates: Non-empty list of validated ClientUpdate instances.
        reference_state_dict: Optional global model state_dict. If provided,
                              every update is validated against this reference
                              before aggregation.

    Returns:
        Aggregated state_dict mapping parameter names to aggregated tensors.

    Raises:
        ValueError: If updates is empty, or contains updates with mismatched
                    versions, keys, shapes, or invalid sample counts.
    """
    if not updates:
        raise ValueError("Cannot aggregate an empty list of client updates.")

    # 1. Validate uniform model version across all updates
    first_version = updates[0].model_version
    for upd in updates[1:]:
        if upd.model_version != first_version:
            raise ValueError(
                f"Cannot aggregate updates with mismatched model versions: "
                f"client '{updates[0].client_id}' has '{first_version}', but "
                f"client '{upd.client_id}' has '{upd.model_version}'."
            )

    # 2. If reference_state_dict is given, validate every update against it
    ref = reference_state_dict if reference_state_dict is not None else updates[0].state_dict
    for upd in updates:
        val_res = validate_state_dict_structure(
            candidate_state_dict=upd.state_dict,
            reference_state_dict=ref,
            client_id=upd.client_id,
        )
        if not val_res.is_valid:
            raise ValueError(
                f"Incompatible update from client '{upd.client_id}': {val_res.reason}"
            )

    # 3. Compute total samples
    total_samples = sum(upd.num_samples for upd in updates)
    if total_samples <= 0:
        raise ValueError(
            f"Total samples across all updates must be > 0, got {total_samples}."
        )

    # 4. Perform weighted aggregation
    aggregated: dict[str, torch.Tensor] = OrderedDict()
    param_keys = list(ref.keys())

    for key in param_keys:
        ref_tensor = ref[key]
        if not isinstance(ref_tensor, torch.Tensor):
            raise TypeError(
                f"Parameter '{key}' in reference state is not a torch.Tensor."
            )

        # For floating point parameters, accumulate weighted sum
        if torch.is_floating_point(ref_tensor) or torch.is_complex(ref_tensor):
            accum = torch.zeros_like(ref_tensor)
            for upd in updates:
                weight = upd.num_samples / total_samples
                cand_tensor = upd.state_dict[key].to(device=accum.device, dtype=accum.dtype)
                accum.add_(cand_tensor, alpha=weight)
            aggregated[key] = accum
        else:
            # Non-floating point tensors (e.g. num_batches_tracked in BatchNorm)
            # Take the value from the client with the highest number of samples
            primary_update = max(updates, key=lambda u: u.num_samples)
            aggregated[key] = primary_update.state_dict[key].clone()

    return aggregated
