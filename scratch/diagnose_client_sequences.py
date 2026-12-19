"""
Diagnostic script: Inspect sequence-level class distribution per client for UNSW-NB15 M3B pipeline.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.unsw_config import UNSW_CLASS_NAMES, UNSW_NUM_CLASSES
from src.data.unsw_preprocessing import UNSWDataPreprocessor, load_unsw_nb15
from src.data.sequence_builder import build_grouped_unsw_sequences
from run_fl_unsw_nb15 import partition_unsw_non_iid, SEED, NUM_CLIENTS, ALPHA, SEQ_LEN

def analyze_client_sequences():
    data_path = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
    prep_path = PROJECT_ROOT / "artifacts" / "unsw_preprocessor.pkl"

    print("Loading preprocessor and training data...")
    preprocessor = UNSWDataPreprocessor.load(prep_path)
    train_df = load_unsw_nb15(data_path)
    X, y = preprocessor.transform(train_df, has_labels=True)
    proto_arr = train_df["proto"].astype(str).values
    service_arr = train_df["service"].astype(str).values

    print("Partitioning Non-IID (alpha=0.5, min_class_ratio=0.05, samples_per_client=10000)...")
    partitions = partition_unsw_non_iid(
        features=X,
        labels=y,
        proto=proto_arr,
        service=service_arr,
        num_clients=NUM_CLIENTS,
        alpha=ALPHA,
        min_class_ratio=0.05,
        samples_per_client=10000,
        seed=SEED,
    )

    print("\n" + "=" * 80)
    print("CLIENT SEQUENCE-LEVEL CLASS DISTRIBUTIONS (BEFORE OVERSAMPLING)")
    print("=" * 80)

    client_stats = {}

    for cid, (cx, cy, c_proto, c_service) in partitions.items():
        seq_x, seq_y = build_grouped_unsw_sequences(
            features=cx,
            labels=cy,
            proto=c_proto,
            service=c_service,
            seq_len=SEQ_LEN,
            stride=1,
            label_mode="mode",
        )

        counts = pd.Series(seq_y).value_counts().to_dict()
        all_counts = {UNSW_CLASS_NAMES[i]: counts.get(i, 0) for i in range(UNSW_NUM_CLASSES)}
        present_counts = [v for v in all_counts.values() if v > 0]

        min_c = min(present_counts) if present_counts else 0
        max_c = max(present_counts) if present_counts else 0
        imbalance_ratio = (max_c / min_c) if min_c > 0 else float("inf")

        client_stats[cid] = {
            "total_seqs": len(seq_y),
            "class_counts": all_counts,
            "min_count": min_c,
            "max_count": max_c,
            "imbalance_ratio": imbalance_ratio,
        }

        print(f"\n[{cid.upper()}] Total Sequences: {len(seq_y)}")
        print(f"  Min Class Count (present): {min_c}")
        print(f"  Max Class Count          : {max_c}")
        print(f"  Class Imbalance Ratio    : {imbalance_ratio:.2f}:1")
        print("  Class Breakdown:")
        for cname, cnt in all_counts.items():
            pct = (cnt / len(seq_y) * 100) if len(seq_y) > 0 else 0
            print(f"    - {cname:<16}: {cnt:>5} ({pct:>5.2f}%)")

    print("\n" + "=" * 80)
    print("SUMMARY ACROSS ALL 5 CLIENTS (SEQUENCE-LEVEL)")
    print("=" * 80)
    total_seqs = sum(s["total_seqs"] for s in client_stats.values())
    print(f"Total training sequences across clients: {total_seqs:,}")
    for i in range(UNSW_NUM_CLASSES):
        cname = UNSW_CLASS_NAMES[i]
        c_tot = sum(s["class_counts"][cname] for s in client_stats.values())
        pct = c_tot / total_seqs * 100
        print(f"  {cname:<16}: {c_tot:>6} ({pct:>5.2f}%)")

if __name__ == "__main__":
    analyze_client_sequences()
