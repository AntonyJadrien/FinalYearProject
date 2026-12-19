"""
Diagnostic Script: Controlled Comparison of Sequence Construction & Labeling on UNSW-NB15.

Compares:
1. Single-Record Classification (T=1, each connection evaluated independently)
2. Current 10-Record Consecutive Sequence (T=10, arbitrary CSV window, label_mode='last')
3. Meaningful/Grouped Sequence Construction:
   3A. Grouped by ['proto', 'service'] session with label_mode='last'
   3B. Grouped by ['proto', 'service'] session with label_mode='mode' (majority vote)
   3C. Homogeneous Temporal Burst Sequence (T=10 within contiguous runs of the same traffic category)

For each model:
- Same ModelConfig / IntrusionModel architecture (BiGRU + Temporal Attention + Transformer)
- Same optimizer (Adam, lr=1e-3)
- Same balanced class weighting
- Same random seed (42)
- Reports: Accuracy, Macro F1, Weighted F1, Per-Class F1 for all 10 classes
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, accuracy_score, f1_score

from src.data.unsw_config import (
    UNSW_CLASS_NAMES,
    UNSW_NUM_CLASSES,
    UNSW_ATTACK_TO_CLASS,
)
from src.data.unsw_preprocessing import UNSWDataPreprocessor
from src.data.sequence_builder import build_sequences_from_arrays
from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel


def train_and_eval_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    seq_len: int,
    name: str,
    epochs: int = 3,
    batch_size: int = 256,
    lr: float = 1e-3,
    sample_train_limit: int = 60000,
    seed: int = 42,
):
    print("\n" + "=" * 80)
    print(f"EVALUATING: {name}")
    print("=" * 80)
    print(f"Train samples : {len(train_y):,} | Test samples : {len(test_y):,}")
    print(f"Sequence length: {seq_len} | Input dim: {train_x.shape[-1]}")

    # Subsample training set if large for fair, rapid comparison
    if sample_train_limit > 0 and len(train_y) > sample_train_limit:
        rng = np.random.RandomState(seed)
        sub_idx = rng.permutation(len(train_y))[:sample_train_limit]
        tr_x = train_x[sub_idx]
        tr_y = train_y[sub_idx]
    else:
        tr_x = train_x
        tr_y = train_y

    # Calculate balanced class weights
    bincount = np.bincount(tr_y, minlength=UNSW_NUM_CLASSES)
    cw = len(tr_y) / (UNSW_NUM_CLASSES * np.maximum(bincount, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))

    torch.manual_seed(seed)
    cfg = ModelConfig(
        input_dim=train_x.shape[-1],
        seq_len=seq_len,
        num_classes=UNSW_NUM_CLASSES,
        class_mapping=UNSW_CLASS_NAMES,
    )
    model = IntrusionModel(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_dataset = TensorDataset(
        torch.tensor(tr_x, dtype=torch.float32),
        torch.tensor(tr_y, dtype=torch.long),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)
        ep_loss = total_loss / len(train_dataset)
        print(f"  Epoch {ep+1}/{epochs} - Loss: {ep_loss:.4f}")
    train_time = time.time() - t0
    print(f"  Training completed in {train_time:.2f}s")

    # Evaluate on test set
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(test_x), 512):
            bx = torch.tensor(test_x[i:i+512], dtype=torch.float32)
            logits = model(bx)
            preds = torch.argmax(logits, dim=1).numpy()
            all_preds.extend(preds)

    all_preds = np.array(all_preds)
    acc = accuracy_score(test_y, all_preds)
    macro_f1 = f1_score(test_y, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(test_y, all_preds, average="weighted", zero_division=0)

    # Per-class F1
    per_class_f1 = f1_score(test_y, all_preds, labels=list(range(UNSW_NUM_CLASSES)), average=None, zero_division=0)
    per_class_dict = {
        UNSW_CLASS_NAMES.get(i, str(i)): round(float(per_class_f1[i]), 4)
        for i in range(UNSW_NUM_CLASSES)
    }

    print(f"\nRESULTS FOR: {name}")
    print(f"  Accuracy   : {acc * 100:.2f}%")
    print(f"  Macro F1   : {macro_f1 * 100:.2f}%")
    print(f"  Weighted F1: {weighted_f1 * 100:.2f}%")
    print(f"  Per-Class F1:")
    for c_name, val in per_class_dict.items():
        print(f"    - {c_name:<16}: {val:.4f}")

    return {
        "name": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": per_class_dict,
        "all_preds": all_preds,
    }


def main():
    print("=" * 80)
    print("UNSW-NB15 SEQUENCE & LABELING DIAGNOSTIC SUITE")
    print("=" * 80)

    train_path = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
    test_path = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_testing-set.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("\n--- 1. MIXED WINDOW ANALYSIS ON CONSECUTIVE 10-RECORD SLICES ---")
    tr_labels = train_df["attack_cat"].fillna("Normal").astype(str).str.strip().values
    te_labels = test_df["attack_cat"].fillna("Normal").astype(str).str.strip().values

    def get_mix_stats(labels, name):
        total = len(labels) - 10 + 1
        pure, mixed = 0, 0
        diff_classes = []
        for i in range(total):
            u = len(set(labels[i:i+10]))
            diff_classes.append(u)
            if u == 1:
                pure += 1
            else:
                mixed += 1
        print(f"  {name}: {total:,} windows | Pure: {pure:,} ({pure/total*100:.2f}%) | Mixed: {mixed:,} ({mixed/total*100:.2f}%) | Avg Classes/Win: {np.mean(diff_classes):.2f}")
        return total, pure, mixed

    get_mix_stats(tr_labels, "Training Set")
    get_mix_stats(te_labels, "Testing Set")

    # Fit preprocessor
    print("\nFitting UNSW preprocessor...")
    prep = UNSWDataPreprocessor()
    X_train, y_train = prep.fit_transform(train_df)
    X_test, y_test = prep.transform(test_df)
    print(f"Feature dim: {X_train.shape[1]}")

    results = []

    # -------------------------------------------------------------
    # 1. Single-Record Classification (T = 1)
    # -------------------------------------------------------------
    X_tr_1 = X_train[:, np.newaxis, :]  # Shape: (N, 1, 194)
    y_tr_1 = y_train
    X_te_1 = X_test[:, np.newaxis, :]
    y_te_1 = y_test

    res_1 = train_and_eval_model(
        X_tr_1, y_tr_1, X_te_1, y_te_1,
        seq_len=1,
        name="1. Single-Record Classification (T=1)",
        epochs=3,
        batch_size=256,
        sample_train_limit=60000,
    )
    results.append(res_1)

    # -------------------------------------------------------------
    # 2. Current 10-Record Consecutive Sequence (label_mode='last')
    # -------------------------------------------------------------
    X_tr_10, y_tr_10 = build_sequences_from_arrays(X_train, y_train, seq_len=10, stride=1, label_mode="last")
    X_te_10, y_te_10 = build_sequences_from_arrays(X_test, y_test, seq_len=10, stride=1, label_mode="last")

    res_10 = train_and_eval_model(
        X_tr_10, y_tr_10, X_te_10, y_te_10,
        seq_len=10,
        name="2. Current 10-Record Sequence (Consecutive, label_mode='last')",
        epochs=3,
        batch_size=256,
        sample_train_limit=60000,
    )
    results.append(res_10)

    # -------------------------------------------------------------
    # 3A. Grouped Sequence Construction: (proto, service) with label_mode='last'
    # -------------------------------------------------------------
    print("\nBuilding Grouped Sequences by (proto, service)...")
    def build_grouped_sequences(df, X_arr, y_arr, group_cols=["proto", "service"], seq_len=10, label_mode="last"):
        seq_x_list = []
        seq_y_list = []
        for _, grp in df.groupby(group_cols, sort=False):
            if len(grp) >= seq_len:
                idx = grp.index.values
                gx = X_arr[idx]
                gy = y_arr[idx]
                sx, sy = build_sequences_from_arrays(gx, gy, seq_len=seq_len, stride=1, label_mode=label_mode)
                seq_x_list.append(sx)
                seq_y_list.append(sy)
        return np.concatenate(seq_x_list, axis=0), np.concatenate(seq_y_list, axis=0)

    X_tr_grp_last, y_tr_grp_last = build_grouped_sequences(train_df, X_train, y_train, label_mode="last")
    X_te_grp_last, y_te_grp_last = build_grouped_sequences(test_df, X_test, y_test, label_mode="last")

    res_3a = train_and_eval_model(
        X_tr_grp_last, y_tr_grp_last, X_te_grp_last, y_te_grp_last,
        seq_len=10,
        name="3A. Grouped (proto, service) Sequences (label_mode='last')",
        epochs=3,
        batch_size=256,
        sample_train_limit=60000,
    )
    results.append(res_3a)

    # -------------------------------------------------------------
    # 3B. Grouped Sequence Construction: (proto, service) with label_mode='mode'
    # -------------------------------------------------------------
    print("\nBuilding Grouped Sequences by (proto, service) with Majority-Vote Labeling...")
    def build_grouped_sequences_mode(df, X_arr, y_arr, group_cols=["proto", "service"], seq_len=10):
        seq_x_list = []
        seq_y_list = []
        from scipy import stats
        for _, grp in df.groupby(group_cols, sort=False):
            if len(grp) >= seq_len:
                idx = grp.index.values
                gx = X_arr[idx]
                gy = y_arr[idx]
                for i in range(len(gx) - seq_len + 1):
                    seq_x_list.append(gx[i:i+seq_len])
                    # Majority vote label in the window
                    win_y = gy[i:i+seq_len]
                    vals, counts = np.unique(win_y, return_counts=True)
                    seq_y_list.append(vals[np.argmax(counts)])
        return np.array(seq_x_list, dtype=np.float32), np.array(seq_y_list, dtype=np.int64)

    X_tr_grp_mode, y_tr_grp_mode = build_grouped_sequences_mode(train_df, X_train, y_train)
    X_te_grp_mode, y_te_grp_mode = build_grouped_sequences_mode(test_df, X_test, y_test)

    res_3b = train_and_eval_model(
        X_tr_grp_mode, y_tr_grp_mode, X_te_grp_mode, y_te_grp_mode,
        seq_len=10,
        name="3B. Grouped (proto, service) Sequences (label_mode='mode'/majority)",
        epochs=3,
        batch_size=256,
        sample_train_limit=60000,
    )
    results.append(res_3b)

    # -------------------------------------------------------------
    # 3C. Homogeneous Temporal Burst Sequence (Pure traffic sequences)
    # -------------------------------------------------------------
    print("\nBuilding Homogeneous Temporal Burst Sequences (Contiguous Category Runs)...")
    def build_homogeneous_burst_sequences(X_arr, y_arr, seq_len=10):
        seq_x_list = []
        seq_y_list = []
        # Find contiguous runs of the same class label
        n = len(y_arr)
        start = 0
        while start < n:
            end = start + 1
            while end < n and y_arr[end] == y_arr[start]:
                end += 1
            run_len = end - start
            if run_len >= seq_len:
                gx = X_arr[start:end]
                gy = y_arr[start:end]
                sx, sy = build_sequences_from_arrays(gx, gy, seq_len=seq_len, stride=1, label_mode="last")
                seq_x_list.append(sx)
                seq_y_list.append(sy)
            start = end
        return np.concatenate(seq_x_list, axis=0), np.concatenate(seq_y_list, axis=0)

    X_tr_burst, y_tr_burst = build_homogeneous_burst_sequences(X_train, y_train, seq_len=10)
    X_te_burst, y_te_burst = build_homogeneous_burst_sequences(X_test, y_test, seq_len=10)

    res_3c = train_and_eval_model(
        X_tr_burst, y_tr_burst, X_te_burst, y_te_burst,
        seq_len=10,
        name="3C. Homogeneous Burst Sequences (Zero-Label-Noise Windows)",
        epochs=3,
        batch_size=256,
        sample_train_limit=60000,
    )
    results.append(res_3c)

    # -------------------------------------------------------------
    # COMPARISON SUMMARY TABLE
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print("CONTROLLED DIAGNOSTIC COMPARISON TABLE")
    print("=" * 90)
    print(f"{'Methodology':<45} | {'Accuracy':<10} | {'Macro F1':<10} | {'Weighted F1':<12}")
    print("-" * 90)
    for r in results:
        print(f"{r['name']:<45} | {r['accuracy']*100:>8.2f}% | {r['macro_f1']*100:>8.2f}% | {r['weighted_f1']*100:>10.2f}%")
    print("=" * 90)

    print("\n" + "=" * 90)
    print("PER-CLASS F1 COMPARISON TABLE")
    print("=" * 90)
    header = f"{'Class Name':<16} | " + " | ".join(f"M{i+1}" for i in range(len(results)))
    print(header)
    print("-" * len(header))
    for c_idx in range(UNSW_NUM_CLASSES):
        c_name = UNSW_CLASS_NAMES[c_idx]
        row_str = f"{c_name:<16} | "
        for r in results:
            val = r['per_class_f1'][c_name]
            row_str += f"{val*100:>5.1f}% | "
        print(row_str)
    print("=" * 90)


if __name__ == "__main__":
    main()
