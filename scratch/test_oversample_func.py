"""
Verification of oversample_local_client_sequences logic.
"""
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.unsw_config import UNSW_CLASS_NAMES, UNSW_NUM_CLASSES

def oversample_local_client_sequences(
    seq_x: np.ndarray,
    seq_y: np.ndarray,
    oversampling_ratio: float = 0.25,
    max_samples_per_class: int = 1500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Controlled minority oversampling strictly inside local client training sequences.

    For each class present in the client:
        target_count = min(int(max_class_count * oversampling_ratio), max_samples_per_class)
        If current_count < target_count:
            Keep all original samples
            Sample (target_count - current_count) with replacement
            Concatenate
    Classes absent in this client remain absent (0 samples).
    """
    rng = np.random.default_rng(seed)
    unique_classes, orig_counts = np.unique(seq_y, return_counts=True)
    count_dict = dict(zip(unique_classes, orig_counts))
    max_class_count = max(orig_counts) if len(orig_counts) > 0 else 0

    new_x_list = []
    new_y_list = []
    stats = {}

    for c in range(UNSW_NUM_CLASSES):
        c_name = UNSW_CLASS_NAMES[c]
        orig_c = count_dict.get(c, 0)
        if orig_c == 0:
            stats[c_name] = {"before": 0, "after": 0, "multiplier": 0.0}
            continue

        c_indices = np.where(seq_y == c)[0]
        # Calculate target count
        target_c = min(int(max_class_count * oversampling_ratio), max_samples_per_class)
        target_c = max(orig_c, target_c)  # Never reduce existing samples

        # Keep all original samples
        selected_indices = list(c_indices)

        # Oversample minority if needed
        needed = target_c - orig_c
        if needed > 0:
            oversampled_idx = rng.choice(c_indices, size=needed, replace=True)
            selected_indices.extend(oversampled_idx)

        new_x_list.append(seq_x[selected_indices])
        new_y_list.append(seq_y[selected_indices])

        mult = len(selected_indices) / orig_c
        stats[c_name] = {
            "before": orig_c,
            "after": len(selected_indices),
            "multiplier": round(mult, 2),
        }

    new_x = np.concatenate(new_x_list, axis=0)
    new_y = np.concatenate(new_y_list, axis=0)

    # Shuffle training sequences so mini-batches are well-mixed
    perm = rng.permutation(len(new_y))
    new_x = new_x[perm]
    new_y = new_y[perm]

    return new_x, new_y, stats

if __name__ == "__main__":
    # Test with dummy data
    N = 100
    dummy_x = np.zeros((N, 10, 194))
    dummy_y = np.array([0]*70 + [1]*20 + [5]*10)
    nx, ny, st = oversample_local_client_sequences(dummy_x, dummy_y, oversampling_ratio=0.25, max_samples_per_class=50)
    print("Dummy test stats:")
    for k, v in st.items():
        if v["before"] > 0:
            print(f"  {k}: before={v['before']}, after={v['after']}, mult={v['multiplier']}")
    print("New shapes:", nx.shape, ny.shape)
