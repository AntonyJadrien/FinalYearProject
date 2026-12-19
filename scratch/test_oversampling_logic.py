"""
Test and simulate controlled sequence-level oversampling logic on clients.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.unsw_config import UNSW_CLASS_NAMES, UNSW_NUM_CLASSES

# Client class counts from diagnostic run
client_counts = {
    "client_1": {0: 427, 1: 1150, 3: 2, 5: 1977, 6: 5772, 7: 12},
    "client_2": {0: 5146, 1: 498, 2: 200, 3: 27, 4: 775, 5: 1195, 6: 1046, 7: 109},
    "client_3": {0: 7908, 1: 332, 3: 3, 4: 206, 5: 354, 6: 568, 7: 227},
    "client_4": {0: 4076, 1: 505, 2: 254, 4: 2286, 5: 367, 6: 894, 7: 367, 8: 78},
    "client_5": {0: 2232, 1: 2534, 3: 2, 4: 287, 5: 2818, 6: 565, 7: 563},
}

def simulate_oversampling(ratio=0.25, max_samples_per_class=1500, max_multiplier=10):
    print("=" * 80)
    print(f"SIMULATION: ratio={ratio}, max_cap={max_samples_per_class}, max_multiplier={max_multiplier}x")
    print("=" * 80)

    for cid, counts in client_counts.items():
        max_c = max(counts.values())
        print(f"\n--- {cid.upper()} (Max count: {max_c}) ---")
        new_counts = {}
        for c in range(10):
            orig = counts.get(c, 0)
            if orig == 0:
                new_c = 0
            else:
                target = int(min(max_c * ratio, max_samples_per_class))
                if max_multiplier:
                    target = min(target, orig * max_multiplier)
                new_c = max(orig, target)
            new_counts[c] = new_c
            if orig > 0:
                mult = new_c / orig
                cname = UNSW_CLASS_NAMES[c]
                print(f"  {cname:<16}: {orig:>5} -> {new_c:>5} (x{mult:>5.2f})")
        print(f"Total seqs: {sum(counts.values())} -> {sum(new_counts.values())}")

if __name__ == "__main__":
    print("--- Option 1: Pure ratio 0.25 with max_samples 1500, no multiplier cap ---")
    simulate_oversampling(ratio=0.25, max_samples_per_class=1500, max_multiplier=None)

    print("\n--- Option 2: Ratio 0.25 with max_samples 1500, max_multiplier 10x ---")
    simulate_oversampling(ratio=0.25, max_samples_per_class=1500, max_multiplier=10)
