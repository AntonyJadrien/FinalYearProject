from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.data.preprocessing import NSLDataPreprocessor
from src.data.sequence_builder import build_sequences_from_arrays
from src.data.config import NSL_KDD_COLUMNS

from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

SEQ_LEN = 10
BATCH_SIZE = 32
NUM_CLASSES = 5

GLOBAL_MODEL_PATH = Path("artifacts/global_model.pt")

TEST_DATA_PATH = Path("data/raw/KDDTest+.txt")


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FINAL GLOBAL MODEL EVALUATION")
print("=" * 70)


# ============================================================
# 1. CHECK GLOBAL MODEL
# ============================================================

print("\n[1/5] Checking global model...")

if not GLOBAL_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Global model not found: {GLOBAL_MODEL_PATH}\n"
        "Run 'python run_fl_zkp.py' first."
    )

print(f"Global model: {GLOBAL_MODEL_PATH}")


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("\n[2/5] Loading KDDTest+...")

test_df = pd.read_csv(
    TEST_DATA_PATH,
    header=None,
    names=NSL_KDD_COLUMNS,
)

print(f"Test samples: {len(test_df)}")


# ============================================================
# 3. PREPROCESS TEST DATA
# ============================================================

print("\n[3/5] Preprocessing KDDTest+...")

# ------------------------------------------------------------
# IMPORTANT:
# The preprocessing must use the SAME feature representation
# as training.
#
# Therefore, fit the preprocessor on KDDTrain+ and only then
# transform KDDTest+.
# ------------------------------------------------------------

preprocessor = NSLDataPreprocessor()

train_df = pd.read_csv(
    "data/raw/KDDTrain+.txt",
    header=None,
    names=NSL_KDD_COLUMNS,
)

# Fit preprocessing using training data.
preprocessor.fit(train_df)

# Transform unseen test data.
X_test, y_test = preprocessor.transform(test_df)

print(f"Test features: {X_test.shape}")
print(f"Test labels  : {y_test.shape}")
print(f"Feature dimension: {X_test.shape[1]}")


# ============================================================
# 4. BUILD TEST SEQUENCES
# ============================================================

print("\n[4/5] Building test sequences...")

X_test_seq, y_test_seq = build_sequences_from_arrays(
    features=X_test,
    labels=y_test,
    seq_len=SEQ_LEN,
    stride=1,
    label_mode="last",
)

print(f"Test sequences: {X_test_seq.shape}")
print(f"Test targets  : {y_test_seq.shape}")


# ------------------------------------------------------------
# Convert to PyTorch tensors.
# ------------------------------------------------------------

X_tensor = torch.tensor(
    X_test_seq,
    dtype=torch.float32,
)

y_tensor = torch.tensor(
    y_test_seq,
    dtype=torch.long,
)

test_dataset = TensorDataset(
    X_tensor,
    y_tensor,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ============================================================
# 5. LOAD GLOBAL MODEL AND EVALUATE
# ============================================================

print("\n[5/5] Evaluating global model...")

config = ModelConfig(
    input_dim=X_test.shape[1],
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES,
)

model = IntrusionModel(config)

# ------------------------------------------------------------
# Load the model obtained after federated aggregation.
# ------------------------------------------------------------

state_dict = torch.load(
    GLOBAL_MODEL_PATH,
    map_location="cpu",
)

model.load_state_dict(state_dict)

model.eval()


# ------------------------------------------------------------
# Run inference.
# ------------------------------------------------------------

all_predictions = []
all_targets = []

with torch.no_grad():

    for inputs, targets in test_loader:

        outputs = model(inputs)

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            targets.cpu().numpy()
        )


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    all_targets,
    all_predictions,
)

precision = precision_score(
    all_targets,
    all_predictions,
    average="weighted",
    zero_division=0,
)

recall = recall_score(
    all_targets,
    all_predictions,
    average="weighted",
    zero_division=0,
)

f1 = f1_score(
    all_targets,
    all_predictions,
    average="weighted",
    zero_division=0,
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL EVALUATION RESULTS")
print("=" * 70)

print(f"Test sequences : {len(all_targets)}")
print(f"Accuracy       : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1-score       : {f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "-" * 70)
print("CLASSIFICATION REPORT")
print("-" * 70)

class_names = [
    "Normal",
    "DoS",
    "Probe",
    "R2L",
    "U2R",
]

print(
    classification_report(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0,
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("-" * 70)
print("CONFUSION MATRIX")
print("-" * 70)

cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
)

print(cm)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION COMPLETED")
print("=" * 70)

print(
    "Pipeline:"
)

print(
    "KDDTrain+ preprocessing -> "
    "Non-IID FL -> Local training -> "
    "ZKP verification -> FedAvg -> "
    "Global model -> KDDTest+ evaluation"
)

print("=" * 70)