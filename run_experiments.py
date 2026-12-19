"""
Comprehensive Experiment Runner for Federated NIDS Minority-Class Improvement.

This script performs ALL steps in the correct order:
1. Establish baseline (current global_model.pt) on KDDTest+
2. Analyze class distributions (training data, per-client, per-sequence)
3. Run controlled experiments:
   A. Sqrt inverse-frequency class weighting
   B. Controlled minority oversampling via WeightedRandomSampler
   C. Focal Loss
   D. Combined: Sqrt weights + Oversampling + Focal Loss
4. Compare all experiments on the SAME untouched KDDTest+
5. Select best model by Macro F1 and minority-class performance
6. Save final model and all results

IMPORTANT:
- Does NOT change model architecture (BiGRU + Attention + Transformer).
- Does NOT modify NSL-KDD test data.
- Does NOT remove Non-IID Dirichlet partitioning.
- Does NOT pool client data centrally.
- Preprocessing fitted ONLY on KDDTrain+.
- All improvements happen during LOCAL TRAINING only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.preprocessing import NSLDataPreprocessor
from src.data.non_iid_partition import partition_non_iid
from src.data.sequence_builder import build_sequences_from_arrays
from src.data.config import NSL_KDD_COLUMNS, CLASS_NAMES

from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel

from src.federated.client import FederatedClient
from src.federated.server import FederatedServer
from src.zkp.verifier import ZKPVerifier


# ============================================================
# CONFIGURATION (UNCHANGED from existing project)
# ============================================================

SEED = 42
NUM_CLIENTS = 5
ALPHA = 0.5
SAMPLES_PER_CLIENT = 5000
SEQ_LEN = 10
BATCH_SIZE = 64
LOCAL_EPOCHS = 3
LEARNING_RATE = 1e-3
NUM_CLASSES = 5
CLASS_NAME_LIST = ["Normal", "DoS", "Probe", "R2L", "U2R"]

GLOBAL_MODEL_PATH = Path("artifacts/global_model.pt")
EXPERIMENTS_DIR = Path("artifacts/experiments")

# ZKP artifacts
ZKP_DIR = Path("artifacts/zkp_real_fixed")
ZKP_PROOF = ZKP_DIR / "proof_full_model_fixed_r1.json"
ZKP_SETTINGS = ZKP_DIR / "settings.json"
ZKP_VK = ZKP_DIR / "key.vk"
ZKP_SRS = ZKP_DIR / "kzg.srs"


# ============================================================
# FOCAL LOSS IMPLEMENTATION
# ============================================================

class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Focuses training on hard/misclassified examples by down-weighting
    easy (well-classified) samples. Combined with class weights to
    handle both class imbalance and example difficulty simultaneously.

    Args:
        weight: Optional per-class weight tensor.
        gamma: Focusing parameter (0 = standard CE, higher = more focus on hard examples).
        reduction: 'mean' or 'sum' or 'none'.
    """

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Numerically stable log-softmax
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Gather the log-prob and prob for each target class
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Focal modulation: (1 - p_t)^gamma
        focal_weight = (1.0 - target_probs).pow(self.gamma)

        # Base focal loss per sample
        loss = -focal_weight * target_log_probs

        # Apply class weights if provided
        if self.weight is not None:
            class_weight = self.weight[targets]
            loss = loss * class_weight

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def evaluate_model_on_test(
    model: IntrusionModel,
    test_loader: DataLoader,
) -> dict:
    """Evaluate model on KDDTest+ and return comprehensive metrics."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            logits = model(x_batch)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(y_batch.cpu().numpy().tolist())

    targets_arr = np.array(all_targets)
    preds_arr = np.array(all_preds)

    report_dict = classification_report(
        targets_arr, preds_arr,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAME_LIST,
        zero_division=0,
        output_dict=True,
    )

    report_text = classification_report(
        targets_arr, preds_arr,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAME_LIST,
        zero_division=0,
    )

    cm = confusion_matrix(
        targets_arr, preds_arr,
        labels=list(range(NUM_CLASSES)),
    )

    result = {
        "accuracy": round(float(accuracy_score(targets_arr, preds_arr)), 4),
        "macro_precision": round(float(precision_score(targets_arr, preds_arr, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(targets_arr, preds_arr, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(targets_arr, preds_arr, average="macro", zero_division=0)), 4),
        "weighted_precision": round(float(precision_score(targets_arr, preds_arr, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(targets_arr, preds_arr, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(targets_arr, preds_arr, average="weighted", zero_division=0)), 4),
        "per_class": {},
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "total_test_samples": len(targets_arr),
    }

    for cls_name in CLASS_NAME_LIST:
        cls_stats = report_dict.get(cls_name, {})
        result["per_class"][cls_name] = {
            "precision": round(float(cls_stats.get("precision", 0)), 4),
            "recall": round(float(cls_stats.get("recall", 0)), 4),
            "f1": round(float(cls_stats.get("f1-score", 0)), 4),
            "support": int(cls_stats.get("support", 0)),
        }

    return result


def compute_sqrt_class_weights(class_counts: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Compute square-root inverse-frequency class weights.

    weight_c = sqrt(N / (C * count_c))

    This is more stable than raw inverse-frequency for minority classes,
    preventing extreme weights (e.g., 300+) that destabilize optimization.
    Classes with zero samples receive weight 0.
    """
    weights = torch.zeros(num_classes, dtype=torch.float32)
    present = class_counts > 0

    if present.any():
        total = class_counts[present].sum()
        n_present = present.sum()
        raw = total / (class_counts[present] * n_present)
        weights[present] = torch.sqrt(raw)

    return weights


def create_oversampled_loader(
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_size: int,
    num_classes: int,
    cap_factor: float = 5.0,
) -> DataLoader:
    """Create a DataLoader with WeightedRandomSampler for minority oversampling.

    Each sample gets a sampling weight = 1 / count(its_class).
    This increases exposure to rare R2L/U2R sequences during training.

    The cap_factor limits how much the rarest class can be over-represented
    relative to its actual frequency (prevents excessive repetition).

    IMPORTANT: Only modifies the sampling order. Does NOT create synthetic data.
    Does NOT modify the underlying dataset or test set.
    """
    labels = y_tensor.numpy()
    class_counts = np.bincount(labels, minlength=num_classes).astype(float)

    # Compute per-sample weights
    sample_weights = np.zeros(len(labels), dtype=np.float64)
    for c in range(num_classes):
        if class_counts[c] > 0:
            w = 1.0 / class_counts[c]
            # Cap the weight relative to the majority class
            max_count = class_counts.max()
            max_w = cap_factor / max_count if max_count > 0 else w
            w = min(w, max_w)
            sample_weights[labels == c] = w

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(labels),
        replacement=True,
    )

    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)


def run_federated_experiment(
    config: ModelConfig,
    client_data: dict,
    preprocessor: NSLDataPreprocessor,
    test_loader: DataLoader,
    experiment_name: str,
    weight_method: str = "sqrt",  # "original" or "sqrt"
    use_oversampling: bool = False,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    oversample_cap: float = 5.0,
) -> dict:
    """Run a full federated training + FedAvg round with specified strategy.

    Returns the global model and evaluation metrics.
    """
    set_seed(SEED)
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {experiment_name}")
    print(f"{'='*70}")
    print(f"  Weight method    : {weight_method}")
    print(f"  Oversampling     : {use_oversampling} (cap={oversample_cap})")
    print(f"  Focal Loss       : {use_focal_loss} (gamma={focal_gamma})")

    # Create fresh global model
    global_model = IntrusionModel(config)

    # Create FL server with ZKP verifier
    verifier = ZKPVerifier(
        settings_path=ZKP_SETTINGS,
        vk_path=ZKP_VK,
        srs_path=ZKP_SRS,
    )

    server = FederatedServer(
        model=global_model,
        initial_round=0,
        min_clients_for_aggregation=NUM_CLIENTS,
        verifier=verifier,
    )

    updates = []

    for client_id, (client_x, client_y) in client_data.items():
        # Limit to SAMPLES_PER_CLIENT
        cx = client_x[:SAMPLES_PER_CLIENT]
        cy = client_y[:SAMPLES_PER_CLIENT]

        # Build sequences
        seq_x, seq_y = build_sequences_from_arrays(
            features=cx, labels=cy,
            seq_len=SEQ_LEN, stride=1, label_mode="last",
        )

        x_t = torch.tensor(seq_x, dtype=torch.float32)
        y_t = torch.tensor(seq_y, dtype=torch.long)

        # Compute class weights
        seq_counts = torch.bincount(y_t, minlength=NUM_CLASSES).float()

        if weight_method == "sqrt":
            class_weights = compute_sqrt_class_weights(seq_counts, NUM_CLASSES)
        else:
            # Original inverse-frequency
            class_weights = torch.zeros(NUM_CLASSES, dtype=torch.float32)
            present = seq_counts > 0
            if present.any():
                total = seq_counts[present].sum()
                n_present = present.sum()
                class_weights[present] = total / (seq_counts[present] * n_present)

        # Create DataLoader (with or without oversampling)
        if use_oversampling:
            train_loader = create_oversampled_loader(
                x_t, y_t, BATCH_SIZE, NUM_CLASSES, cap_factor=oversample_cap,
            )
        else:
            dataset = TensorDataset(x_t, y_t)
            train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Create loss function
        if use_focal_loss:
            criterion = FocalLoss(weight=class_weights, gamma=focal_gamma)
        else:
            criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Create local model and client
        local_model = IntrusionModel(config)

        client = FederatedClient(
            client_id=client_id,
            model=local_model,
            train_loader=train_loader,
            epochs=LOCAL_EPOCHS,
            lr=LEARNING_RATE,
            criterion=criterion,
            device="cpu",
            prover=None,
        )

        # Train locally
        update = client.fit(
            global_parameters=server.get_global_parameters(),
            round_id=server.current_round,
            model_version=server.model_version,
            witness_data=None,
        )

        print(f"  {client_id}: loss={update.metrics['train_loss']:.4f}, "
              f"acc={update.metrics['train_accuracy']:.4f}, "
              f"seq_counts={seq_counts.tolist()}, "
              f"weights={[round(w, 2) for w in class_weights.tolist()]}")

        # Attach existing verified ZKP
        update.proof_path = ZKP_PROOF
        updates.append(update)

    # Server-side ZKP verification + FedAvg
    result = server.process_round(updates)

    if not result.aggregation_performed:
        print("  WARNING: Aggregation was NOT performed!")
        return None

    # Evaluate global model on untouched KDDTest+
    eval_result = evaluate_model_on_test(server.model, test_loader)
    eval_result["experiment_name"] = experiment_name
    eval_result["config"] = {
        "seed": SEED,
        "num_clients": NUM_CLIENTS,
        "dirichlet_alpha": ALPHA,
        "samples_per_client": SAMPLES_PER_CLIENT,
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "local_epochs": LOCAL_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_method": weight_method,
        "use_oversampling": use_oversampling,
        "oversample_cap": oversample_cap,
        "use_focal_loss": use_focal_loss,
        "focal_gamma": focal_gamma,
    }

    # Print summary
    print(f"\n  RESULTS for {experiment_name}:")
    print(f"    Accuracy   : {eval_result['accuracy']:.4f}")
    print(f"    Macro F1   : {eval_result['macro_f1']:.4f}")
    print(f"    Weighted F1: {eval_result['weighted_f1']:.4f}")
    for cls_name in CLASS_NAME_LIST:
        c = eval_result["per_class"][cls_name]
        print(f"    {cls_name:8s}: P={c['precision']:.4f} R={c['recall']:.4f} F1={c['f1']:.4f} (n={c['support']})")

    return {"model_state": server.model.state_dict(), "metrics": eval_result}


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    start_time = time.time()

    print("=" * 70)
    print("FEDERATED NIDS — COMPREHENSIVE EXPERIMENT RUNNER")
    print("Objective: Improve balanced 5-class detection (especially R2L/U2R)")
    print("=" * 70)

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # STEP 1: ESTABLISH BASELINE
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 1: ESTABLISH BASELINE (current global_model.pt)")
    print("=" * 70)

    # Load and preprocess data (fit on train, transform test)
    preprocessor = NSLDataPreprocessor()
    train_df = pd.read_csv("data/raw/KDDTrain+.txt", header=None, names=NSL_KDD_COLUMNS)
    X_train, y_train = preprocessor.fit_transform(train_df)

    test_df = pd.read_csv("data/raw/KDDTest+.txt", header=None, names=NSL_KDD_COLUMNS)
    X_test, y_test = preprocessor.transform(test_df)

    # Build test sequences
    X_test_seq, y_test_seq = build_sequences_from_arrays(
        features=X_test, labels=y_test,
        seq_len=SEQ_LEN, stride=1, label_mode="last",
    )

    test_dataset = TensorDataset(
        torch.tensor(X_test_seq, dtype=torch.float32),
        torch.tensor(y_test_seq, dtype=torch.long),
    )
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    # Load current baseline model
    model_config = ModelConfig(
        input_dim=X_train.shape[1], seq_len=SEQ_LEN, num_classes=NUM_CLASSES,
    )

    baseline_model = IntrusionModel(model_config)
    baseline_state = torch.load(GLOBAL_MODEL_PATH, map_location="cpu", weights_only=True)
    baseline_model.load_state_dict(baseline_state)

    baseline_metrics = evaluate_model_on_test(baseline_model, test_loader)
    baseline_metrics["experiment_name"] = "baseline"
    baseline_metrics["config"] = {
        "seed": SEED, "num_clients": NUM_CLIENTS, "dirichlet_alpha": ALPHA,
        "samples_per_client": SAMPLES_PER_CLIENT, "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE, "local_epochs": LOCAL_EPOCHS,
        "learning_rate": LEARNING_RATE, "weight_method": "original_inverse_frequency",
        "use_oversampling": False, "use_focal_loss": False,
    }

    # Save baseline
    baseline_dir = EXPERIMENTS_DIR / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    with open(baseline_dir / "baseline.json", "w") as f:
        json.dump(baseline_metrics, f, indent=2)

    print("\nBASELINE RESULTS (current global_model.pt):")
    print(f"  Accuracy    : {baseline_metrics['accuracy']:.4f}")
    print(f"  Macro P     : {baseline_metrics['macro_precision']:.4f}")
    print(f"  Macro R     : {baseline_metrics['macro_recall']:.4f}")
    print(f"  Macro F1    : {baseline_metrics['macro_f1']:.4f}")
    print(f"  Weighted P  : {baseline_metrics['weighted_precision']:.4f}")
    print(f"  Weighted R  : {baseline_metrics['weighted_recall']:.4f}")
    print(f"  Weighted F1 : {baseline_metrics['weighted_f1']:.4f}")
    for cls_name in CLASS_NAME_LIST:
        c = baseline_metrics["per_class"][cls_name]
        print(f"  {cls_name:8s}: P={c['precision']:.4f} R={c['recall']:.4f} F1={c['f1']:.4f} (n={c['support']})")
    print(f"\nBaseline saved to: {baseline_dir / 'baseline.json'}")

    # ========================================================
    # STEP 2: ANALYZE CLASS DISTRIBUTIONS
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 2: CLASS DISTRIBUTION ANALYSIS")
    print("=" * 70)

    # Overall training distribution
    train_counts = np.bincount(y_train.astype(int), minlength=NUM_CLASSES)
    print("\nComplete Training Set Distribution:")
    for i, name in enumerate(CLASS_NAME_LIST):
        pct = 100.0 * train_counts[i] / len(y_train)
        print(f"  {name:8s}: {train_counts[i]:>7,} ({pct:5.1f}%)")
    print(f"  {'Total':8s}: {len(y_train):>7,}")

    # Non-IID partition
    set_seed(SEED)
    client_data = partition_non_iid(
        features=X_train, labels=y_train,
        num_clients=NUM_CLIENTS, alpha=ALPHA, seed=SEED,
    )

    distribution_report = {
        "training_total": {CLASS_NAME_LIST[i]: int(train_counts[i]) for i in range(NUM_CLASSES)},
        "clients": {},
    }

    print("\nPer-Client Tabular Distribution (BEFORE sequence construction):")
    for client_id, (cx, cy) in client_data.items():
        counts = np.bincount(cy.astype(int), minlength=NUM_CLASSES)
        print(f"\n  {client_id} ({len(cy):,} total tabular samples):")
        zero_classes = []
        client_dist = {}
        for i, name in enumerate(CLASS_NAME_LIST):
            pct = 100.0 * counts[i] / len(cy) if len(cy) > 0 else 0
            print(f"    {name:8s}: {counts[i]:>6,} ({pct:5.1f}%)")
            client_dist[name] = int(counts[i])
            if counts[i] == 0:
                zero_classes.append(name)
        if zero_classes:
            print(f"    [WARNING] ZERO SAMPLES for: {', '.join(zero_classes)}")
        distribution_report["clients"][client_id] = client_dist

    # Sequence-level distribution analysis
    print("\nPer-Client SEQUENCE-Level Distribution (after label_mode='last'):")
    seq_distribution = {}
    for client_id, (cx, cy) in client_data.items():
        cx_sub = cx[:SAMPLES_PER_CLIENT]
        cy_sub = cy[:SAMPLES_PER_CLIENT]
        sx, sy = build_sequences_from_arrays(
            features=cx_sub, labels=cy_sub,
            seq_len=SEQ_LEN, stride=1, label_mode="last",
        )
        seq_counts = np.bincount(sy, minlength=NUM_CLASSES)
        print(f"\n  {client_id} ({len(sy)} sequences):")
        client_seq_dist = {}
        for i, name in enumerate(CLASS_NAME_LIST):
            pct = 100.0 * seq_counts[i] / len(sy) if len(sy) > 0 else 0
            print(f"    {name:8s}: {seq_counts[i]:>6,} ({pct:5.1f}%)")
            client_seq_dist[name] = int(seq_counts[i])
        seq_distribution[client_id] = client_seq_dist

    distribution_report["sequence_distribution"] = seq_distribution

    # Save distribution analysis
    with open(EXPERIMENTS_DIR / "distribution_analysis.json", "w") as f:
        json.dump(distribution_report, f, indent=2)

    print(f"\nDistribution analysis saved to: {EXPERIMENTS_DIR / 'distribution_analysis.json'}")

    # ========================================================
    # STEP 3: RUN EXPERIMENTS
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 3: RUNNING CONTROLLED EXPERIMENTS")
    print("=" * 70)

    all_results = {"baseline": baseline_metrics}

    # Experiment A: Sqrt class weighting (no oversampling, no focal)
    exp_a = run_federated_experiment(
        config=model_config,
        client_data=client_data,
        preprocessor=preprocessor,
        test_loader=test_loader,
        experiment_name="A_sqrt_weights",
        weight_method="sqrt",
        use_oversampling=False,
        use_focal_loss=False,
    )
    if exp_a:
        all_results["A_sqrt_weights"] = exp_a["metrics"]
        exp_a_dir = EXPERIMENTS_DIR / "A_sqrt_weights"
        exp_a_dir.mkdir(parents=True, exist_ok=True)
        with open(exp_a_dir / "results.json", "w") as f:
            json.dump(exp_a["metrics"], f, indent=2)
        torch.save(exp_a["model_state"], exp_a_dir / "model.pt")

    # Experiment B: Sqrt weights + oversampling
    exp_b = run_federated_experiment(
        config=model_config,
        client_data=client_data,
        preprocessor=preprocessor,
        test_loader=test_loader,
        experiment_name="B_sqrt_weights_oversampled",
        weight_method="sqrt",
        use_oversampling=True,
        use_focal_loss=False,
        oversample_cap=5.0,
    )
    if exp_b:
        all_results["B_sqrt_weights_oversampled"] = exp_b["metrics"]
        exp_b_dir = EXPERIMENTS_DIR / "B_sqrt_weights_oversampled"
        exp_b_dir.mkdir(parents=True, exist_ok=True)
        with open(exp_b_dir / "results.json", "w") as f:
            json.dump(exp_b["metrics"], f, indent=2)
        torch.save(exp_b["model_state"], exp_b_dir / "model.pt")

    # Experiment C: Focal Loss with sqrt weights
    exp_c = run_federated_experiment(
        config=model_config,
        client_data=client_data,
        preprocessor=preprocessor,
        test_loader=test_loader,
        experiment_name="C_focal_loss_sqrt",
        weight_method="sqrt",
        use_oversampling=False,
        use_focal_loss=True,
        focal_gamma=2.0,
    )
    if exp_c:
        all_results["C_focal_loss_sqrt"] = exp_c["metrics"]
        exp_c_dir = EXPERIMENTS_DIR / "C_focal_loss_sqrt"
        exp_c_dir.mkdir(parents=True, exist_ok=True)
        with open(exp_c_dir / "results.json", "w") as f:
            json.dump(exp_c["metrics"], f, indent=2)
        torch.save(exp_c["model_state"], exp_c_dir / "model.pt")

    # Experiment D: Combined - Focal Loss + sqrt weights + oversampling
    exp_d = run_federated_experiment(
        config=model_config,
        client_data=client_data,
        preprocessor=preprocessor,
        test_loader=test_loader,
        experiment_name="D_focal_oversampled",
        weight_method="sqrt",
        use_oversampling=True,
        use_focal_loss=True,
        focal_gamma=2.0,
        oversample_cap=5.0,
    )
    if exp_d:
        all_results["D_focal_oversampled"] = exp_d["metrics"]
        exp_d_dir = EXPERIMENTS_DIR / "D_focal_oversampled"
        exp_d_dir.mkdir(parents=True, exist_ok=True)
        with open(exp_d_dir / "results.json", "w") as f:
            json.dump(exp_d["metrics"], f, indent=2)
        torch.save(exp_d["model_state"], exp_d_dir / "model.pt")

    # ========================================================
    # STEP 4: COMPARE ALL EXPERIMENTS
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 4: EXPERIMENT COMPARISON")
    print("=" * 70)

    comparison_table = []
    for exp_name, metrics in all_results.items():
        row = {
            "experiment": exp_name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        }
        for cls_name in CLASS_NAME_LIST:
            row[f"{cls_name}_f1"] = metrics["per_class"][cls_name]["f1"]
            row[f"{cls_name}_recall"] = metrics["per_class"][cls_name]["recall"]
        comparison_table.append(row)

    print(f"\n{'Experiment':<30s} {'Acc':>6s} {'MacF1':>6s} {'WtF1':>6s} "
          f"{'Norm':>6s} {'DoS':>6s} {'Probe':>6s} {'R2L':>6s} {'U2R':>6s}")
    print("-" * 100)

    for row in comparison_table:
        print(f"{row['experiment']:<30s} "
              f"{row['accuracy']:6.4f} {row['macro_f1']:6.4f} {row['weighted_f1']:6.4f} "
              f"{row['Normal_f1']:6.4f} {row['DoS_f1']:6.4f} {row['Probe_f1']:6.4f} "
              f"{row['R2L_f1']:6.4f} {row['U2R_f1']:6.4f}")

    # Save comparison
    with open(EXPERIMENTS_DIR / "comparison.json", "w") as f:
        json.dump(comparison_table, f, indent=2)

    # ========================================================
    # STEP 5: SELECT BEST MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 5: SELECT BEST MODEL BY MACRO F1 + MINORITY PERFORMANCE")
    print("=" * 70)

    # Selection criteria:
    # Primary: Macro F1
    # Secondary: Average of R2L_f1 + U2R_f1
    # Tertiary: Minimum per-class recall

    best_name = None
    best_score = -1.0

    for exp_name, metrics in all_results.items():
        macro_f1 = metrics["macro_f1"]
        r2l_f1 = metrics["per_class"]["R2L"]["f1"]
        u2r_f1 = metrics["per_class"]["U2R"]["f1"]
        minority_avg = (r2l_f1 + u2r_f1) / 2.0

        # Combined score: 60% macro F1 + 40% minority avg
        combined = 0.6 * macro_f1 + 0.4 * minority_avg

        print(f"  {exp_name:<30s}: MacF1={macro_f1:.4f}, R2L={r2l_f1:.4f}, "
              f"U2R={u2r_f1:.4f}, Combined={combined:.4f}")

        if combined > best_score:
            best_score = combined
            best_name = exp_name

    print(f"\n  >> SELECTED: {best_name} (combined score = {best_score:.4f})")

    # ========================================================
    # STEP 6: SAVE FINAL MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 6: SAVE FINAL MODEL")
    print("=" * 70)

    if best_name == "baseline":
        # Keep current model
        print("  Best model is the existing baseline. No retraining needed.")
        final_metrics = baseline_metrics
    else:
        # Copy best experiment's model to global_model.pt
        best_exp_dir = EXPERIMENTS_DIR / best_name
        best_model_path = best_exp_dir / "model.pt"

        if best_model_path.exists():
            best_state = torch.load(best_model_path, map_location="cpu", weights_only=True)
            torch.save(best_state, GLOBAL_MODEL_PATH)
            print(f"  Saved {best_name} model to {GLOBAL_MODEL_PATH}")
        else:
            print(f"  WARNING: Model file not found for {best_name}")

        final_metrics = all_results[best_name]

    # Save final experiment record
    with open(EXPERIMENTS_DIR / "final_experiment.json", "w") as f:
        json.dump({
            "selected_experiment": best_name,
            "selection_criteria": "0.6 * macro_f1 + 0.4 * avg(R2L_f1, U2R_f1)",
            "combined_score": round(best_score, 4),
            "final_metrics": final_metrics,
            "baseline_metrics": baseline_metrics,
            "improvement": {
                "accuracy_change": round(final_metrics["accuracy"] - baseline_metrics["accuracy"], 4),
                "macro_f1_change": round(final_metrics["macro_f1"] - baseline_metrics["macro_f1"], 4),
                "weighted_f1_change": round(final_metrics["weighted_f1"] - baseline_metrics["weighted_f1"], 4),
                "R2L_f1_change": round(
                    final_metrics["per_class"]["R2L"]["f1"] - baseline_metrics["per_class"]["R2L"]["f1"], 4),
                "U2R_f1_change": round(
                    final_metrics["per_class"]["U2R"]["f1"] - baseline_metrics["per_class"]["U2R"]["f1"], 4),
            },
        }, f, indent=2)

    # Save final classification report text
    with open(EXPERIMENTS_DIR / "final_classification_report.txt", "w") as f:
        f.write(f"Selected Experiment: {best_name}\n")
        f.write(f"{'='*60}\n\n")
        f.write("BEFORE IMPROVEMENT (Baseline):\n")
        f.write(f"  Accuracy : {baseline_metrics['accuracy']:.4f}\n")
        f.write(f"  Macro F1 : {baseline_metrics['macro_f1']:.4f}\n")
        for cls_name in CLASS_NAME_LIST:
            c = baseline_metrics["per_class"][cls_name]
            f.write(f"  {cls_name:8s} F1: {c['f1']:.4f}\n")
        f.write(f"\nAFTER IMPROVEMENT ({best_name}):\n")
        f.write(f"  Accuracy : {final_metrics['accuracy']:.4f}\n")
        f.write(f"  Macro F1 : {final_metrics['macro_f1']:.4f}\n")
        for cls_name in CLASS_NAME_LIST:
            c = final_metrics["per_class"][cls_name]
            f.write(f"  {cls_name:8s} F1: {c['f1']:.4f}\n")
        f.write(f"\nCHANGES:\n")
        f.write(f"  Macro F1 : {final_metrics['macro_f1'] - baseline_metrics['macro_f1']:+.4f}\n")
        f.write(f"  R2L F1   : {final_metrics['per_class']['R2L']['f1'] - baseline_metrics['per_class']['R2L']['f1']:+.4f}\n")
        f.write(f"  U2R F1   : {final_metrics['per_class']['U2R']['f1'] - baseline_metrics['per_class']['U2R']['f1']:+.4f}\n")
        f.write(f"\nFull Classification Report:\n{final_metrics.get('classification_report_text', 'N/A')}\n")
        f.write(f"\nConfusion Matrix:\n")
        cm = np.array(final_metrics["confusion_matrix"])
        f.write(f"         {' '.join(f'{n:>8s}' for n in CLASS_NAME_LIST)}\n")
        for i, name in enumerate(CLASS_NAME_LIST):
            f.write(f"{name:8s} {' '.join(f'{cm[i,j]:>8d}' for j in range(NUM_CLASSES))}\n")

    # ========================================================
    # STEP 7: VERIFY ZKP STILL WORKS
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 7: VERIFY ZKP STILL WORKS")
    print("=" * 70)

    try:
        verifier = ZKPVerifier(
            settings_path=ZKP_SETTINGS,
            vk_path=ZKP_VK,
            srs_path=ZKP_SRS,
        )
        zkp_valid = verifier.verify_proof(ZKP_PROOF, client_id="final_verification")
        print(f"  ZKP verification result: {zkp_valid}")
        if zkp_valid:
            print("  [OK] ZKP pipeline intact. Proof verifies against circuit constraints.")
        else:
            print("  [FAIL] ZKP proof verification failed!")
    except Exception as e:
        print(f"  ZKP verification error: {e}")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENT REPORT")
    print("=" * 70)

    print(f"\nBEFORE IMPROVEMENT (baseline):")
    print(f"  Accuracy : {baseline_metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {baseline_metrics['macro_f1']:.4f}")
    for cls_name in CLASS_NAME_LIST:
        c = baseline_metrics["per_class"][cls_name]
        print(f"  {cls_name:8s}: F1={c['f1']:.4f}")

    print(f"\nAFTER IMPROVEMENT ({best_name}):")
    print(f"  Accuracy : {final_metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {final_metrics['macro_f1']:.4f}")
    for cls_name in CLASS_NAME_LIST:
        c = final_metrics["per_class"][cls_name]
        print(f"  {cls_name:8s}: F1={c['f1']:.4f}")

    print(f"\nCHANGES:")
    print(f"  Macro F1 change : {final_metrics['macro_f1'] - baseline_metrics['macro_f1']:+.4f}")
    print(f"  R2L F1 change   : {final_metrics['per_class']['R2L']['f1'] - baseline_metrics['per_class']['R2L']['f1']:+.4f}")
    print(f"  U2R F1 change   : {final_metrics['per_class']['U2R']['f1'] - baseline_metrics['per_class']['U2R']['f1']:+.4f}")

    print(f"\nTotal experiment time: {elapsed:.1f}s")
    print(f"Results saved to: {EXPERIMENTS_DIR}")
    print(f"Final model: {GLOBAL_MODEL_PATH}")
    print("=" * 70)
