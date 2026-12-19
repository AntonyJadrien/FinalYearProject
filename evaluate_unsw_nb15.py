"""Independent evaluation script for the UNSW-NB15 Federated Intrusion Detection Global Model."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.unsw_config import (
    UNSW_CLASS_NAMES,
    UNSW_NUM_CLASSES,
)
from src.data.unsw_preprocessing import UNSWDataPreprocessor, load_unsw_nb15
from src.data.sequence_builder import build_sequences_from_arrays, build_grouped_unsw_sequences
from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel

# Paths
GLOBAL_MODEL_PATH = Path("artifacts/global_model_unsw_nb15.pt")
TEST_DATA_PATH = Path("data/raw/unsw_nb15/UNSW_NB15_testing-set.csv")
TRAIN_DATA_PATH = Path("data/raw/unsw_nb15/UNSW_NB15_training-set.csv")
PREPROCESSOR_PATH = Path("artifacts/unsw_preprocessor.pkl")
RESULTS_PATH = Path("artifacts/unsw_evaluation_results.json")
CM_IMAGE_PATH = Path("artifacts/unsw_confusion_matrix.png")

SEQ_LEN = 10
BATCH_SIZE = 128


def evaluate_unsw_model(
    model_path: Path = GLOBAL_MODEL_PATH,
    test_path: Path = TEST_DATA_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    batch_size: int = BATCH_SIZE,
    results_path: Path = RESULTS_PATH,
    cm_image_path: Path = CM_IMAGE_PATH,
) -> dict:
    """Evaluate the UNSW-NB15 global model on the untouched test partition."""
    print("=" * 70)
    print("UNSW-NB15 FEDERATED GLOBAL MODEL EVALUATION")
    print("=" * 70)

    # 1. Load Model
    if not model_path.exists():
        raise FileNotFoundError(f"Global model not found at {model_path}. Run FL training first.")

    # 2. Load Preprocessor (ensure no test leakage)
    if preprocessor_path.exists():
        print(f"Loading fitted preprocessor from {preprocessor_path}...")
        preprocessor = UNSWDataPreprocessor.load(preprocessor_path)
    else:
        print("Fitting preprocessor on training data to prevent test leakage...")
        train_df = load_unsw_nb15(TRAIN_DATA_PATH)
        preprocessor = UNSWDataPreprocessor()
        preprocessor.fit(train_df)
        preprocessor.save(preprocessor_path)

    input_dim = preprocessor.feature_dimension
    print(f"Input feature dimension: {input_dim}")
    print(f"Target classes count   : {UNSW_NUM_CLASSES}")

    config = ModelConfig(
        input_dim=input_dim,
        seq_len=SEQ_LEN,
        num_classes=UNSW_NUM_CLASSES,
        class_mapping=UNSW_CLASS_NAMES,
    )
    model = IntrusionModel(config)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded global model weights from: {model_path}")

    # 3. Load Test Data
    print(f"Loading testing data from {test_path}...")
    test_df = load_unsw_nb15(test_path)
    print(f"Raw test records count: {len(test_df)}")

    # 4. Transform using fitted preprocessor
    X_test, y_test = preprocessor.transform(test_df, has_labels=True)
    print(f"Processed test features: {X_test.shape}")

    # 5. Build Sequences using M3B: (proto, service) grouped with mode labeling
    X_seq, y_seq = build_grouped_unsw_sequences(
        features=X_test,
        labels=y_test,
        proto=test_df["proto"].astype(str).values,
        service=test_df["service"].astype(str).values,
        seq_len=SEQ_LEN,
        stride=1,
        label_mode="mode",
    )
    print(f"Constructed test sequences (M3B grouped + mode): {X_seq.shape} (T={SEQ_LEN})")

    # 6. Run Batched Inference
    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(y_seq, dtype=torch.long),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    all_preds, all_targets = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            logits = model(bx)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(by.cpu().numpy().tolist())

    targets_arr = np.array(all_targets)
    preds_arr = np.array(all_preds)

    class_names = [UNSW_CLASS_NAMES[i] for i in range(UNSW_NUM_CLASSES)]

    acc = float(accuracy_score(targets_arr, preds_arr))
    mac_p = float(precision_score(targets_arr, preds_arr, average="macro", zero_division=0))
    mac_r = float(recall_score(targets_arr, preds_arr, average="macro", zero_division=0))
    mac_f1 = float(f1_score(targets_arr, preds_arr, average="macro", zero_division=0))
    wt_p = float(precision_score(targets_arr, preds_arr, average="weighted", zero_division=0))
    wt_r = float(recall_score(targets_arr, preds_arr, average="weighted", zero_division=0))
    wt_f1 = float(f1_score(targets_arr, preds_arr, average="weighted", zero_division=0))

    report_dict = classification_report(
        targets_arr, preds_arr,
        labels=list(range(UNSW_NUM_CLASSES)),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(
        targets_arr, preds_arr,
        labels=list(range(UNSW_NUM_CLASSES)),
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(targets_arr, preds_arr, labels=list(range(UNSW_NUM_CLASSES)))

    # Compute row-normalized confusion matrix (percentages)
    norm_cm = []
    for row in cm.tolist():
        r_sum = sum(row)
        norm_cm.append([round((v / r_sum) * 100, 1) if r_sum > 0 else 0.0 for v in row])

    results = {
        "dataset": "UNSW-NB15",
        "model_file": str(model_path.name),
        "total_test_sequences": len(targets_arr),
        "input_features": input_dim,
        "sequence_length": SEQ_LEN,
        "num_classes": UNSW_NUM_CLASSES,
        "accuracy": round(acc, 4),
        "macro_precision": round(mac_p, 4),
        "macro_recall": round(mac_r, 4),
        "macro_f1": round(mac_f1, 4),
        "weighted_precision": round(wt_p, 4),
        "weighted_recall": round(wt_r, 4),
        "weighted_f1": round(wt_f1, 4),
        "per_class": {
            cls: {
                "precision": round(report_dict[cls]["precision"], 4),
                "recall": round(report_dict[cls]["recall"], 4),
                "f1": round(report_dict[cls]["f1-score"], 4),
                "support": report_dict[cls]["support"],
            }
            for cls in class_names if cls in report_dict
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": norm_cm,
        "classes": class_names,
    }

    # 7. Print Report
    print("\n" + "=" * 70)
    print("FINAL EVALUATION METRICS")
    print("=" * 70)
    print(f"Overall Accuracy   : {acc * 100:.2f}%")
    print(f"Macro F1 (Primary) : {mac_f1 * 100:.2f}%")
    print(f"Weighted F1        : {wt_f1 * 100:.2f}%")
    print(f"Macro Precision    : {mac_p * 100:.2f}%")
    print(f"Macro Recall       : {mac_r * 100:.2f}%")
    print("\nCLASSIFICATION REPORT:")
    print(report_text)

    # 8. Save artifacts
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved evaluation metrics to: {results_path}")

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="UNSW-NB15 Global Model Confusion Matrix (Testing Set)",
        ylabel="Actual Ground Truth Class",
        xlabel="Model Predicted Class",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(
                j, i, f"{val}",
                ha="center", va="center", fontsize=7,
                color="white" if val > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(cm_image_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix figure to: {cm_image_path}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate UNSW-NB15 model checkpoint")
    parser.add_argument("--model", type=str, default=str(GLOBAL_MODEL_PATH), help="Path to model checkpoint")
    parser.add_argument("--results-path", type=str, default=str(RESULTS_PATH), help="Path to save evaluation results JSON")
    args = parser.parse_args()

    evaluate_unsw_model(
        model_path=Path(args.model),
        results_path=Path(args.results_path),
    )

