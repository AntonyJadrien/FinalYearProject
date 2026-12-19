"""
Federated Learning Pipeline for UNSW-NB15 Intrusion Detection.

Implements:
1. UNSW-NB15 data ingestion and zero-leakage preprocessing
2. Non-IID client partitioning using Dirichlet distribution (alpha = 0.5, 5 clients)
3. Ordered fixed-length network flow sequence construction (seq_len = 10)
4. Balanced class weight calculation for handling severe class imbalance safely
5. Local training on each client with BiGRU + Temporal Attention + Transformer
6. FedAvg parameter aggregation
7. Saving global model checkpoint and preprocessing artifacts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.non_iid_partition import partition_non_iid
from src.data.sequence_builder import (
    build_sequences_from_arrays,
    build_grouped_unsw_sequences,
    oversample_local_client_sequences,
)
from src.data.unsw_config import (
    UNSW_CLASS_NAMES,
    UNSW_NUM_CLASSES,
)
from src.data.unsw_preprocessing import UNSWDataPreprocessor, load_unsw_nb15
from src.federated.client import FederatedClient
from src.federated.server import FederatedServer
from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
NUM_CLIENTS = 5
ALPHA = 0.5
SEQ_LEN = 10
BATCH_SIZE = 64
LOCAL_EPOCHS = 3
LEARNING_RATE = 1e-3

# Configurable Controlled Minority Oversampling
OVERSAMPLING_ENABLED = False
OVERSAMPLING_RATIO = 0.25
MAX_OVERSAMPLED_PER_CLASS = 1500

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
GLOBAL_MODEL_PATH = PROJECT_ROOT / "artifacts" / "global_model_unsw_nb15.pt"
GLOBAL_MODEL_OVERSAMPLED_PATH = PROJECT_ROOT / "artifacts" / "global_model_unsw_nb15_oversampled.pt"
PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "unsw_preprocessor.pkl"
EXPERIMENT_METRICS_PATH = PROJECT_ROOT / "artifacts" / "unsw_fl_metrics.json"


def partition_unsw_non_iid(
    features: np.ndarray,
    labels: np.ndarray,
    proto: np.ndarray,
    service: np.ndarray,
    num_clients: int = 5,
    alpha: float = 0.5,
    min_class_ratio: float = 0.05,
    samples_per_client: int = 10000,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Partition UNSW-NB15 dataset non-IID with controlled minimum-class coverage.

    1. Applies Dirichlet(alpha=0.5) distribution across clients to preserve genuine Non-IID skew.
    2. Imposes controlled minimum class coverage floor (min_class_ratio=0.05) so every client
       receives sufficient attack samples and no client is Normal-only.
    3. Maintains chronological network flow arrival order within each client partition.
    4. Applies order-preserving timeline sampling if samples_per_client cap is set.
    """
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(labels)
    client_indices = [[] for _ in range(num_clients)]

    for c in unique_classes:
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        n_c = len(idx_c)

        # Sample Dirichlet proportions
        p = rng.dirichlet(np.full(num_clients, alpha))
        # Enforce controlled minimum class coverage floor
        p = np.maximum(p, min_class_ratio)
        p = p / p.sum()

        counts = (p * n_c).astype(int)
        rem = n_c - counts.sum()
        if rem > 0:
            for top_k in np.argsort(-p)[:rem]:
                counts[top_k] += 1

        start = 0
        for k in range(num_clients):
            end = start + counts[k]
            if end > start:
                client_indices[k].extend(idx_c[start:end])
            start = end

    client_data = {}
    for k in range(num_clients):
        k_indices = np.array(sorted(client_indices[k]), dtype=np.int64)

        if samples_per_client > 0 and len(k_indices) > samples_per_client:
            step = len(k_indices) / samples_per_client
            sel_idx = np.array([int(i * step) for i in range(samples_per_client)], dtype=np.int64)
            k_indices = k_indices[sel_idx]

        client_data[f"client_{k+1}"] = (
            features[k_indices],
            labels[k_indices],
            proto[k_indices],
            service[k_indices],
        )

    return client_data


def run_fl_unsw_experiment(
    samples_per_client: int = 10000,
    local_epochs: int = LOCAL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    oversample: bool = OVERSAMPLING_ENABLED,
    oversample_ratio: float = OVERSAMPLING_RATIO,
    max_oversampled_per_class: int = MAX_OVERSAMPLED_PER_CLASS,
    output_model_path: Path | None = None,
    output_metrics_path: Path | None = None,
) -> Dict[str, any]:
    """Execute complete UNSW-NB15 federated learning training run."""
    print("=" * 70)
    print("UNSW-NB15 FEDERATED LEARNING EXPERIMENT (M3B GROUPED + MODE)")
    print("=" * 70)
    print(f"Dataset             : UNSW-NB15")
    print(f"Number of clients   : {NUM_CLIENTS}")
    print(f"Dirichlet alpha     : {ALPHA}")
    print(f"Samples per client  : {samples_per_client}")
    print(f"Sequence length     : {SEQ_LEN}")
    print(f"Grouping strategy   : (proto, service) session boundaries")
    print(f"Labeling mode       : majority/mode within window")
    print(f"Batch size          : {batch_size}")
    print(f"Local epochs        : {local_epochs}")
    print(f"Learning rate       : {learning_rate}")
    print(f"Controlled Oversample: {oversample} (ratio={oversample_ratio}, max_cap={max_oversampled_per_class})")
    print(f"Target classes count: {UNSW_NUM_CLASSES}")
    print("Class names         :")
    for idx, name in sorted(UNSW_CLASS_NAMES.items()):
        print(f"  {idx}: {name}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ------------------------------------------------------------
    # 1. Load and Preprocess Data
    # ------------------------------------------------------------
    print("\n[1/5] Loading and preprocessing UNSW-NB15 training data...")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"UNSW-NB15 training dataset not found at: {DATA_PATH}")

    train_df = load_unsw_nb15(DATA_PATH)
    print(f"Loaded raw training rows: {len(train_df)}")

    preprocessor = UNSWDataPreprocessor()
    X, y = preprocessor.fit_transform(train_df)
    preprocessor.save(PREPROCESSOR_PATH)
    print(f"Total tabular rows  : {len(X)}")

    proto_arr = train_df["proto"].astype(str).values
    service_arr = train_df["service"].astype(str).values

    # ------------------------------------------------------------
    # 2. Non-IID Partitioning with Controlled Class Coverage
    # ------------------------------------------------------------
    print("\n[2/5] Partitioning data non-IID across clients (alpha = 0.5, min_class_ratio = 0.05)...")
    partitions = partition_unsw_non_iid(
        features=X,
        labels=y,
        proto=proto_arr,
        service=service_arr,
        num_clients=NUM_CLIENTS,
        alpha=ALPHA,
        min_class_ratio=0.05,
        samples_per_client=samples_per_client,
        seed=SEED,
    )

    client_distribution_info = {}
    client_loaders = {}
    client_weights = {}
    total_training_sequences = 0

    print("\n" + "=" * 80)
    print("CLIENT CLASS DISTRIBUTIONS (BEFORE/AFTER LOCAL OVERSAMPLING):")
    print("=" * 80)

    for cid_idx, (cid, (cx, cy, c_proto, c_service)) in enumerate(partitions.items()):
        # Sequence Construction strictly within client boundary using M3B: (proto, service) grouping + mode labeling
        seq_x, seq_y = build_grouped_unsw_sequences(
            features=cx,
            labels=cy,
            proto=c_proto,
            service=c_service,
            seq_len=SEQ_LEN,
            stride=1,
            label_mode="mode",
        )
        total_training_sequences += len(seq_y)

        # Class counts before oversampling
        class_counts_before = pd.Series(seq_y).value_counts().sort_index().to_dict()

        if oversample:
            seq_x_train, seq_y_train, oversample_stats = oversample_local_client_sequences(
                seq_x=seq_x,
                seq_y=seq_y,
                oversampling_ratio=oversample_ratio,
                max_samples_per_class=max_oversampled_per_class,
                num_classes=UNSW_NUM_CLASSES,
                class_names=UNSW_CLASS_NAMES,
                seed=SEED + cid_idx,
            )
            class_counts_after = pd.Series(seq_y_train).value_counts().sort_index().to_dict()
        else:
            seq_x_train, seq_y_train = seq_x, seq_y
            class_counts_after = class_counts_before
            oversample_stats = {
                UNSW_CLASS_NAMES[i]: {
                    "before": class_counts_before.get(i, 0),
                    "after": class_counts_before.get(i, 0),
                    "multiplier": 1.0 if class_counts_before.get(i, 0) > 0 else 0.0,
                }
                for i in range(UNSW_NUM_CLASSES)
            }

        client_distribution_info[cid] = {
            "tabular_samples": len(cy),
            "original_sequences": len(seq_y),
            "training_sequences": len(seq_y_train),
            "class_distribution_before": {
                UNSW_CLASS_NAMES.get(k, str(k)): int(v) for k, v in class_counts_before.items()
            },
            "class_distribution_after": {
                UNSW_CLASS_NAMES.get(k, str(k)): int(v) for k, v in class_counts_after.items()
            },
            "oversample_stats": oversample_stats,
        }

        # Calculate balanced class weights for local loss on training sequences
        seq_tensor_y = torch.tensor(seq_y_train, dtype=torch.long)
        bincount = torch.bincount(seq_tensor_y, minlength=UNSW_NUM_CLASSES).float()
        cw = torch.zeros(UNSW_NUM_CLASSES, dtype=torch.float32)
        present = bincount > 0
        if present.any():
            tot_p = bincount[present].sum()
            num_p = present.sum()
            cw[present] = tot_p / (bincount[present] * num_p)
        client_weights[cid] = cw

        normal_count_b = class_counts_before.get(0, 0)
        attack_count_b = sum(v for k, v in class_counts_before.items() if k != 0)
        attack_classes_count_b = sum(1 for k, v in class_counts_before.items() if k != 0 and v > 0)
        normal_pct_b = (normal_count_b / len(seq_y) * 100) if len(seq_y) > 0 else 0.0

        print(f"\n--- {cid.upper()} ---")
        print(f"  Tabular rows: {len(cy)} | Original Sequences: {len(seq_y)} | Training Sequences: {len(seq_y_train)}")
        print(f"  Original: Normal={normal_count_b} ({normal_pct_b:.1f}%), Attacks={attack_count_b} across {attack_classes_count_b} attack classes")
        if oversample:
            print(f"  [CONTROLLED OVERSAMPLING: ratio={oversample_ratio}, max_cap={max_oversampled_per_class}]")
            print(f"  {'Class Name':<16} | {'Before':<8} | {'After':<8} | {'Multiplier':<10}")
            print("  " + "-" * 50)
            for c_idx in range(UNSW_NUM_CLASSES):
                c_name = UNSW_CLASS_NAMES[c_idx]
                st = oversample_stats.get(c_name, {})
                bef = st.get("before", 0)
                aft = st.get("after", 0)
                mult = st.get("multiplier", 0.0)
                if bef > 0 or aft > 0:
                    print(f"  {c_name:<16} | {bef:>8} | {aft:>8} | x{mult:>6.2f}")
        else:
            print(f"  Class breakdown:")
            for k_class, count in sorted(class_counts_before.items()):
                c_name = UNSW_CLASS_NAMES.get(k_class, str(k_class))
                print(f"    - {c_name:<16}: {count:>5} ({count / len(seq_y) * 100:>5.2f}%)")

        dataset = TensorDataset(
            torch.tensor(seq_x_train, dtype=torch.float32),
            seq_tensor_y,
        )
        client_loaders[cid] = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print("\n" + "=" * 80)
    print(f"Total training sequences across all clients: {total_training_sequences}")
    print("=" * 80)

    # ------------------------------------------------------------
    # 3. Model Architecture
    # ------------------------------------------------------------
    print("\n[3/5] Initializing Global Model Architecture...")
    model_config = ModelConfig(
        input_dim=X.shape[1],
        seq_len=SEQ_LEN,
        num_classes=UNSW_NUM_CLASSES,
        class_mapping=UNSW_CLASS_NAMES,
    )
    global_model = IntrusionModel(model_config)
    print(f"Model architecture  : BiGRU + Temporal Attention + Transformer Encoder")
    print(f"Input dimension     : {model_config.input_dim}")
    print(f"Sequence length     : {model_config.seq_len}")
    print(f"Classes             : {model_config.num_classes}")

    # ------------------------------------------------------------
    # 4. Federated Training
    # ------------------------------------------------------------
    print("\n[4/5] Executing Federated Learning Round...")
    server = FederatedServer(
        model=global_model,
        initial_round=0,
        min_clients_for_aggregation=NUM_CLIENTS,
        verifier=None,  # ZKP verified separately as independent cryptographic module
    )

    global_params = server.get_global_parameters()
    client_metrics = {}
    updates = []

    for cid, loader in client_loaders.items():
        print(f"\n--- Training Client: {cid} ---")
        client_model = IntrusionModel(model_config)
        client = FederatedClient(
            client_id=cid,
            model=client_model,
            train_loader=loader,
            epochs=local_epochs,
            lr=learning_rate,
            class_weights=client_weights[cid],
            device="cpu",
            prover=None,
        )

        t0 = time.time()
        update = client.fit(
            global_parameters=global_params,
            round_id=server.current_round,
            model_version=server.model_version,
        )
        elapsed = time.time() - t0

        client_metrics[cid] = {
            "loss": float(update.metrics.get("train_loss", 0.0)),
            "accuracy": float(update.metrics.get("train_accuracy", 0.0)),
            "samples": update.num_samples,
            "training_time": round(elapsed, 2),
        }
        print(
            f"  {cid} finished in {elapsed:.2f}s | "
            f"Loss: {client_metrics[cid]['loss']:.4f} | "
            f"Accuracy: {client_metrics[cid]['accuracy'] * 100:.2f}%"
        )
        updates.append(update)

    # ------------------------------------------------------------
    # 5. Server FedAvg Aggregation
    # ------------------------------------------------------------
    print("\n[5/5] Performing FedAvg Aggregation on Server...")
    round_result = server.process_round(updates)
    print(f"FedAvg Aggregation successful:")
    print(f"  Accepted clients  : {round_result.accepted_clients}")
    print(f"  Rejected clients  : {round_result.rejected_clients}")
    print(f"  Aggregated samples: {round_result.num_accepted_samples}")
    print(f"  Global model ver  : {round_result.model_version_after}")

    # Save final global model
    target_model_path = output_model_path or (
        GLOBAL_MODEL_OVERSAMPLED_PATH if oversample else GLOBAL_MODEL_PATH
    )
    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(server.model.state_dict(), target_model_path)
    print(f"\nSaved UNSW-NB15 global model checkpoint to: {target_model_path}")

    target_metrics_path = output_metrics_path or (
        EXPERIMENT_METRICS_PATH.parent / "unsw_fl_metrics_oversampled.json"
        if oversample
        else EXPERIMENT_METRICS_PATH
    )

    experiment_summary = {
        "dataset": "UNSW-NB15",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_clients": NUM_CLIENTS,
        "alpha": ALPHA,
        "input_dim": X.shape[1],
        "seq_len": SEQ_LEN,
        "num_classes": UNSW_NUM_CLASSES,
        "classes": [UNSW_CLASS_NAMES[i] for i in range(UNSW_NUM_CLASSES)],
        "samples_per_client": samples_per_client,
        "oversample_enabled": oversample,
        "oversample_ratio": oversample_ratio if oversample else 0.0,
        "max_oversampled_per_class": max_oversampled_per_class if oversample else 0,
        "total_original_sequences": total_training_sequences,
        "client_distribution": client_distribution_info,
        "client_metrics": client_metrics,
        "aggregation": {
            "accepted_clients": round_result.accepted_clients,
            "rejected_clients": round_result.rejected_clients,
            "total_samples": round_result.num_accepted_samples,
        },
        "checkpoint_path": str(target_model_path),
    }

    target_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_metrics_path, "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, indent=2)
    print(f"Saved FL experiment summary to: {target_metrics_path}")

    return experiment_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UNSW-NB15 Federated Learning Pipeline")
    parser.add_argument(
        "--samples",
        type=int,
        default=10000,
        help="Number of tabular samples per client (default: 10000)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=LOCAL_EPOCHS,
        help=f"Number of local epochs per client (default: {LOCAL_EPOCHS})",
    )
    parser.add_argument(
        "--oversample",
        action="store_true",
        default=OVERSAMPLING_ENABLED,
        help="Enable controlled local minority oversampling (default: False)",
    )
    parser.add_argument(
        "--oversample-ratio",
        type=float,
        default=OVERSAMPLING_RATIO,
        help=f"Oversampling ratio relative to client max class count (default: {OVERSAMPLING_RATIO})",
    )
    parser.add_argument(
        "--max-oversampled-per-class",
        type=int,
        default=MAX_OVERSAMPLED_PER_CLASS,
        help=f"Cap on oversampled sequences per class (default: {MAX_OVERSAMPLED_PER_CLASS})",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default=None,
        help="Custom output model checkpoint path",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default=None,
        help="Custom output metrics json path",
    )
    args = parser.parse_args()

    run_fl_unsw_experiment(
        samples_per_client=args.samples,
        local_epochs=args.epochs,
        oversample=args.oversample,
        oversample_ratio=args.oversample_ratio,
        max_oversampled_per_class=args.max_oversampled_per_class,
        output_model_path=Path(args.model_out) if args.model_out else None,
        output_metrics_path=Path(args.metrics_out) if args.metrics_out else None,
    )

