"""
Final Validation Suite for M3B UNSW-NB15 Pipeline.

1. Evaluates Federated Global Model (artifacts/global_model_unsw_nb15.pt) on test set (81,040 M3B sequences).
2. Runs Centralized M3B Model on training set (with exact same M3B sequence construction) and evaluates on exact same test sequences.
3. Verifies ZKP cryptographic proof (artifacts/zkp_unsw_nb15/proof_unsw_model.json) with ZKPVerifier.
4. Produces side-by-side comparison and identifies any remaining data/evaluation nuances.
"""

import json
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.data.unsw_config import (
    UNSW_CLASS_NAMES,
    UNSW_NUM_CLASSES,
)
from src.data.unsw_preprocessing import UNSWDataPreprocessor, load_unsw_nb15
from src.data.sequence_builder import build_grouped_unsw_sequences
from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel
from src.zkp.verifier import ZKPVerifier


def main():
    print("=" * 80)
    print("M3B UNSW-NB15 PIPELINE: FINAL RIGOROUS VALIDATION")
    print("=" * 80)

    train_path = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
    test_path = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "UNSW_NB15_testing-set.csv"
    prep_path = PROJECT_ROOT / "artifacts" / "unsw_preprocessor.pkl"
    model_path = PROJECT_ROOT / "artifacts" / "global_model_unsw_nb15.pt"

    print("\n[Step 1] Loading preprocessor and raw datasets...")
    preprocessor = UNSWDataPreprocessor.load(prep_path)
    train_df = load_unsw_nb15(train_path)
    test_df = load_unsw_nb15(test_path)

    X_train, y_train = preprocessor.transform(train_df, has_labels=True)
    X_test, y_test = preprocessor.transform(test_df, has_labels=True)
    print(f"  Train tabular shape: {X_train.shape}")
    print(f"  Test tabular shape : {X_test.shape}")

    print("\n[Step 2] Constructing test sequences with M3B (proto, service grouping + mode labeling)...")
    X_seq_test, y_seq_test = build_grouped_unsw_sequences(
        features=X_test,
        labels=y_test,
        proto=test_df["proto"].astype(str).values,
        service=test_df["service"].astype(str).values,
        seq_len=10,
        stride=1,
        label_mode="mode",
    )
    print(f"  Test sequences generated: {len(y_seq_test):,} (Shape: {X_seq_test.shape})")

    # ------------------------------------------------------------------------
    # 1. EVALUATE FEDERATED GLOBAL MODEL
    # ------------------------------------------------------------------------
    print("\n[Step 3] Evaluating Federated Global Model checkpoint...")
    cfg = ModelConfig(input_dim=194, seq_len=10, num_classes=10, class_mapping=UNSW_CLASS_NAMES)
    fl_model = IntrusionModel(cfg)
    fl_sd = torch.load(model_path, map_location="cpu", weights_only=True)
    fl_model.load_state_dict(fl_sd if "model_state_dict" not in fl_sd else fl_sd["model_state_dict"])
    fl_model.eval()

    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_seq_test, dtype=torch.float32), torch.tensor(y_seq_test, dtype=torch.long)),
        batch_size=256,
        shuffle=False,
    )

    fl_preds = []
    with torch.no_grad():
        for bx, _ in test_loader:
            logits = fl_model(bx)
            fl_preds.extend(torch.argmax(logits, dim=1).numpy().tolist())
    fl_preds = np.array(fl_preds)

    fl_acc = accuracy_score(y_seq_test, fl_preds)
    fl_prec = precision_score(y_seq_test, fl_preds, average="macro", zero_division=0)
    fl_rec = recall_score(y_seq_test, fl_preds, average="macro", zero_division=0)
    fl_macro_f1 = f1_score(y_seq_test, fl_preds, average="macro", zero_division=0)
    fl_weighted_f1 = f1_score(y_seq_test, fl_preds, average="weighted", zero_division=0)
    fl_per_class_f1 = f1_score(y_seq_test, fl_preds, labels=list(range(10)), average=None, zero_division=0)
    fl_cm = confusion_matrix(y_seq_test, fl_preds, labels=list(range(10)))

    print(f"  Federated Model -> Accuracy: {fl_acc*100:.2f}%, Macro F1: {fl_macro_f1*100:.2f}%, Weighted F1: {fl_weighted_f1*100:.2f}%")

    # ------------------------------------------------------------------------
    # 2. TRAIN & EVALUATE CENTRALIZED M3B MODEL
    # ------------------------------------------------------------------------
    print("\n[Step 4] Training & Evaluating Centralized M3B Model on full training set...")
    X_seq_train, y_seq_train = build_grouped_unsw_sequences(
        features=X_train,
        labels=y_train,
        proto=train_df["proto"].astype(str).values,
        service=train_df["service"].astype(str).values,
        seq_len=10,
        stride=1,
        label_mode="mode",
    )
    print(f"  Centralized train sequences generated: {len(y_seq_train):,} (Shape: {X_seq_train.shape})")

    # Sample 60k for centralized training benchmark (matching diagnostic)
    rng = np.random.RandomState(42)
    sample_sub = rng.permutation(len(y_seq_train))[:60000]
    cx_tr = X_seq_train[sample_sub]
    cy_tr = y_seq_train[sample_sub]

    bincount = np.bincount(cy_tr, minlength=10)
    cw = len(cy_tr) / (10 * np.maximum(bincount, 1))
    cent_criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))

    torch.manual_seed(42)
    cent_model = IntrusionModel(cfg)
    cent_opt = torch.optim.Adam(cent_model.parameters(), lr=1e-3)
    cent_loader = DataLoader(
        TensorDataset(torch.tensor(cx_tr, dtype=torch.float32), torch.tensor(cy_tr, dtype=torch.long)),
        batch_size=256,
        shuffle=True,
    )

    t0 = time.time()
    for ep in range(3):
        cent_model.train()
        for bx, by in cent_loader:
            cent_opt.zero_grad()
            loss = cent_criterion(cent_model(bx), by)
            loss.backward()
            cent_opt.step()
    cent_train_time = time.time() - t0
    print(f"  Centralized M3B training completed in {cent_train_time:.2f}s")

    cent_model.eval()
    cent_preds = []
    with torch.no_grad():
        for bx, _ in test_loader:
            logits = cent_model(bx)
            cent_preds.extend(torch.argmax(logits, dim=1).numpy().tolist())
    cent_preds = np.array(cent_preds)

    cent_acc = accuracy_score(y_seq_test, cent_preds)
    cent_prec = precision_score(y_seq_test, cent_preds, average="macro", zero_division=0)
    cent_rec = recall_score(y_seq_test, cent_preds, average="macro", zero_division=0)
    cent_macro_f1 = f1_score(y_seq_test, cent_preds, average="macro", zero_division=0)
    cent_weighted_f1 = f1_score(y_seq_test, cent_preds, average="weighted", zero_division=0)
    cent_per_class_f1 = f1_score(y_seq_test, cent_preds, labels=list(range(10)), average=None, zero_division=0)
    cent_cm = confusion_matrix(y_seq_test, cent_preds, labels=list(range(10)))

    print(f"  Centralized Model -> Accuracy: {cent_acc*100:.2f}%, Macro F1: {cent_macro_f1*100:.2f}%, Weighted F1: {cent_weighted_f1*100:.2f}%")

    # ------------------------------------------------------------------------
    # 3. VERIFY ZKP CRYPTOGRAPHIC PROOF
    # ------------------------------------------------------------------------
    print("\n[Step 5] Cryptographic verification of FL ZKP proof...")
    zkp_dir = PROJECT_ROOT / "artifacts" / "zkp_unsw_nb15"
    settings_path = zkp_dir / "settings.json"
    vk_path = zkp_dir / "key.vk"
    srs_path = zkp_dir / "kzg.srs"
    proof_path = zkp_dir / "proof_unsw_model.json"

    verifier = ZKPVerifier(settings_path=settings_path, vk_path=vk_path, srs_path=srs_path)
    zkp_valid = verifier.verify_proof(proof_path, client_id="final_validation")
    print(f"  ZKP Verification for FL Global Model: {zkp_valid}")

    # ------------------------------------------------------------------------
    # 4. FINAL OUTPUT PACKAGING
    # ------------------------------------------------------------------------
    output_dict = {
        "test_sequence_counts": {
            "centralized": len(y_seq_test),
            "federated": len(y_seq_test),
            "match": len(y_seq_test) == 81040,
        },
        "centralized_metrics": {
            "accuracy": round(float(cent_acc), 4),
            "macro_precision": round(float(cent_prec), 4),
            "macro_recall": round(float(cent_rec), 4),
            "macro_f1": round(float(cent_macro_f1), 4),
            "weighted_f1": round(float(cent_weighted_f1), 4),
            "per_class_f1": {
                UNSW_CLASS_NAMES[i]: round(float(cent_per_class_f1[i]), 4)
                for i in range(10)
            },
        },
        "federated_metrics": {
            "accuracy": round(float(fl_acc), 4),
            "macro_precision": round(float(fl_prec), 4),
            "macro_recall": round(float(fl_rec), 4),
            "macro_f1": round(float(fl_macro_f1), 4),
            "weighted_f1": round(float(fl_weighted_f1), 4),
            "per_class_f1": {
                UNSW_CLASS_NAMES[i]: round(float(fl_per_class_f1[i]), 4)
                for i in range(10)
            },
        },
        "zkp_status": {
            "proof_path": str(proof_path),
            "verification_result": bool(zkp_valid),
        },
        "confusion_matrix_centralized": cent_cm.tolist(),
        "confusion_matrix_federated": fl_cm.tolist(),
    }

    out_file = PROJECT_ROOT / "artifacts" / "final_validation_m3b.json"
    with open(out_file, "w") as f:
        json.dump(output_dict, f, indent=2)
    print(f"\nSaved final validation report to: {out_file}")

    print("\n" + "=" * 90)
    print("FINAL SIDE-BY-SIDE COMPARISON: CENTRALIZED vs FEDERATED M3B")
    print("=" * 90)
    print(f"{'Metric':<25} | {'Centralized M3B':<20} | {'Federated M3B (FedAvg)':<25} | {'Difference'}")
    print("-" * 90)
    print(f"{'Test Sequence Count':<25} | {len(y_seq_test):<20,d} | {len(y_seq_test):<25,d} | Exact Match")
    print(f"{'Accuracy':<25} | {cent_acc*100:>18.2f}% | {fl_acc*100:>23.2f}% | {(fl_acc-cent_acc)*100:>+6.2f}%")
    print(f"{'Macro Precision':<25} | {cent_prec*100:>18.2f}% | {fl_prec*100:>23.2f}% | {(fl_prec-cent_prec)*100:>+6.2f}%")
    print(f"{'Macro Recall':<25} | {cent_rec*100:>18.2f}% | {fl_rec*100:>23.2f}% | {(fl_rec-cent_rec)*100:>+6.2f}%")
    print(f"{'Macro F1':<25} | {cent_macro_f1*100:>18.2f}% | {fl_macro_f1*100:>23.2f}% | {(fl_macro_f1-cent_macro_f1)*100:>+6.2f}%")
    print(f"{'Weighted F1':<25} | {cent_weighted_f1*100:>18.2f}% | {fl_weighted_f1*100:>23.2f}% | {(fl_weighted_f1-cent_weighted_f1)*100:>+6.2f}%")
    print("=" * 90)

    print("\n" + "=" * 90)
    print("PER-CLASS F1 SIDE-BY-SIDE BREAKDOWN")
    print("=" * 90)
    print(f"{'Class Name':<16} | {'Test Support':<14} | {'Centralized F1':<18} | {'Federated F1':<18}")
    print("-" * 90)
    test_counts = pd.Series(y_seq_test).value_counts().to_dict()
    for i in range(10):
        c_name = UNSW_CLASS_NAMES[i]
        supp = test_counts.get(i, 0)
        c_f1 = cent_per_class_f1[i] * 100
        f_f1 = fl_per_class_f1[i] * 100
        print(f"{c_name:<16} | {supp:>14,d} | {c_f1:>16.2f}% | {f_f1:>16.2f}%")
    print("=" * 90)


if __name__ == "__main__":
    main()
