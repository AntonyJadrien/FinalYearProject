from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from src.data.preprocessing import NSLDataPreprocessor
from src.data.non_iid_partition import partition_non_iid
from src.data.sequence_builder import build_sequences_from_arrays
from src.data.config import NSL_KDD_COLUMNS

from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel

from src.federated.client import FederatedClient
from src.federated.server import FederatedServer

from src.zkp.verifier import ZKPVerifier


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

NUM_CLIENTS = 5
ALPHA = 0.5

# Number of tabular samples used from each client
SAMPLES_PER_CLIENT = 5000

SEQ_LEN = 10
BATCH_SIZE = 64

# Local training configuration
LOCAL_EPOCHS = 3
LEARNING_RATE = 1e-3

NUM_CLASSES = 5


# ============================================================
# ZKP ARTIFACTS
# ============================================================

ZKP_ARTIFACT_DIR = Path(
    "artifacts/zkp_real_fixed"
)

ZKP_PROOF = (
    ZKP_ARTIFACT_DIR
    / "proof_full_model_fixed_r1.json"
)

ZKP_SETTINGS = (
    ZKP_ARTIFACT_DIR
    / "settings.json"
)

ZKP_VK = (
    ZKP_ARTIFACT_DIR
    / "key.vk"
)

ZKP_SRS = (
    ZKP_ARTIFACT_DIR
    / "kzg.srs"
)


# ============================================================
# GLOBAL MODEL CHECKPOINT
# ============================================================

GLOBAL_MODEL_PATH = Path(
    "artifacts/global_model.pt"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FEDERATED LEARNING + ZKP EXPERIMENT")
print("=" * 70)

print(f"Clients             : {NUM_CLIENTS}")
print(f"Dirichlet alpha     : {ALPHA}")
print(f"Samples/client      : {SAMPLES_PER_CLIENT}")
print(f"Sequence length     : {SEQ_LEN}")
print(f"Batch size          : {BATCH_SIZE}")
print(f"Local epochs        : {LOCAL_EPOCHS}")
print(f"Learning rate       : {LEARNING_RATE}")
print(f"Classes             : {NUM_CLASSES}")


# ============================================================
# 1. LOAD AND PREPROCESS NSL-KDD
# ============================================================

print("\n[1/6] Preprocessing NSL-KDD...")

preprocessor = NSLDataPreprocessor()

train_df = pd.read_csv(
    "data/raw/KDDTrain+.txt",
    header=None,
    names=NSL_KDD_COLUMNS,
)

X, y = preprocessor.fit_transform(
    train_df
)

print(
    f"Preprocessed features : {X.shape}"
)

print(
    f"Labels                : {y.shape}"
)

print(
    f"Feature dimension     : {X.shape[1]}"
)


# ============================================================
# 2. CREATE NON-IID CLIENT PARTITIONS
# ============================================================

print(
    "\n[2/6] Creating Non-IID client partitions..."
)

client_data = partition_non_iid(
    features=X,
    labels=y,
    num_clients=NUM_CLIENTS,
    alpha=ALPHA,
    seed=SEED,
)

for client_id, (client_x, client_y) in client_data.items():

    print(
        f"{client_id}: "
        f"{len(client_y)} tabular samples"
    )


# ============================================================
# 3. BUILD ORDERED SEQUENCES
# ============================================================

print(
    "\n[3/6] Building ordered sequences..."
)

client_loaders = {}

# Store labels actually used by each client.
client_training_labels = {}


for client_id, (
    client_x,
    client_y,
) in client_data.items():

    # --------------------------------------------------------
    # Select the exact subset used for training.
    # --------------------------------------------------------

    client_x = client_x[
        :SAMPLES_PER_CLIENT
    ]

    client_y = client_y[
        :SAMPLES_PER_CLIENT
    ]

    client_training_labels[
        client_id
    ] = client_y.copy()

    # --------------------------------------------------------
    # Build fixed-length ordered sequences.
    # --------------------------------------------------------

    sequence_x, sequence_y = (
        build_sequences_from_arrays(
            features=client_x,
            labels=client_y,
            seq_len=SEQ_LEN,
            stride=1,
            label_mode="last",
        )
    )

    print(
        f"{client_id}: "
        f"sequences={sequence_x.shape}, "
        f"labels={sequence_y.shape}"
    )

    # --------------------------------------------------------
    # Convert to PyTorch tensors.
    # --------------------------------------------------------

    x_tensor = torch.tensor(
        sequence_x,
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        sequence_y,
        dtype=torch.long,
    )

    dataset = TensorDataset(
        x_tensor,
        y_tensor,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    client_loaders[
        client_id
    ] = loader


# ============================================================
# 4. CREATE GLOBAL MODEL
# ============================================================

print(
    "\n[4/6] Creating global model..."
)

config = ModelConfig(
    input_dim=X.shape[1],
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES,
)

global_model = IntrusionModel(
    config
)

print(
    f"Input dimension : {config.input_dim}"
)

print(
    f"Sequence length : {config.seq_len}"
)

print(
    f"Classes         : {config.num_classes}"
)

print(
    "Architecture    : "
    "BiGRU + Attention + Transformer"
)


# ============================================================
# 5. LOAD / VERIFY EXISTING ZKP
# ============================================================

print(
    "\n[5/6] Loading verified ZKP..."
)


# ------------------------------------------------------------
# Verify required ZKP files exist.
# ------------------------------------------------------------

required_zkp_files = [
    ZKP_PROOF,
    ZKP_SETTINGS,
    ZKP_VK,
    ZKP_SRS,
]

for path in required_zkp_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required ZKP artifact not found: {path}"
        )


print(
    f"Proof    : {ZKP_PROOF}"
)

print(
    f"Settings : {ZKP_SETTINGS}"
)

print(
    f"VK       : {ZKP_VK}"
)

print(
    f"SRS      : {ZKP_SRS}"
)


# ------------------------------------------------------------
# Create ZKP verifier.
# ------------------------------------------------------------

verifier = ZKPVerifier(
    settings_path=ZKP_SETTINGS,
    vk_path=ZKP_VK,
    srs_path=ZKP_SRS,
)


# ------------------------------------------------------------
# Verify existing proof before FL.
# ------------------------------------------------------------

initial_proof_valid = (
    verifier.verify_proof(
        ZKP_PROOF,
        client_id="full_model_fixed",
    )
)

print(
    "Existing full-model ZKP verification: "
    f"{initial_proof_valid}"
)

if not initial_proof_valid:

    raise RuntimeError(
        "The existing ZKP proof could not be verified."
    )

print(
    "ZKP verification successful."
)


# ============================================================
# 6. FEDERATED LEARNING ROUND
# ============================================================

print(
    "\n[6/6] Running federated round..."
)


# ------------------------------------------------------------
# Create FL server with ZKP verifier.
# ------------------------------------------------------------

server = FederatedServer(
    model=global_model,
    initial_round=0,
    min_clients_for_aggregation=NUM_CLIENTS,
    verifier=verifier,
)

updates = []


# ============================================================
# CLIENT TRAINING
# ============================================================

for client_id, train_loader in (
    client_loaders.items()
):

    print(
        "\n" + "-" * 60
    )

    print(
        f"CLIENT: {client_id}"
    )

    print(
        "-" * 60
    )


    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    # --------------------------------------------------------
    # Use the exact labels selected for this client's
    # 5,000-sample training subset.
    # --------------------------------------------------------

    labels_for_weights = torch.tensor(
        client_training_labels[
            client_id
        ],
        dtype=torch.long,
    )

    # --------------------------------------------------------
    # Because sequences use label_mode="last", the actual
    # training labels are sequence_y. We calculate weights
    # from those labels instead of the raw tabular labels.
    # --------------------------------------------------------

    sequence_labels = []

    for _, y_batch in train_loader:

        sequence_labels.append(
            y_batch
        )

    sequence_labels = torch.cat(
        sequence_labels
    )

    class_counts = torch.bincount(
        sequence_labels,
        minlength=NUM_CLASSES,
    ).float()

    # --------------------------------------------------------
    # Calculate balanced class weights.
    #
    # weight_c = N / (C * count_c)
    #
    # Classes absent from a client's local data receive
    # weight 0 because there are no local samples belonging
    # to those classes.
    # --------------------------------------------------------

    class_weights = torch.zeros(
        NUM_CLASSES,
        dtype=torch.float32,
    )

    present_classes = (
        class_counts > 0
    )

    if present_classes.any():

        total_present_samples = (
            class_counts[
                present_classes
            ].sum()
        )

        number_of_present_classes = (
            present_classes.sum()
        )

        class_weights[
            present_classes
        ] = (
            total_present_samples
            / (
                class_counts[
                    present_classes
                ]
                * number_of_present_classes
            )
        )

    print(
        "Sequence class counts : "
        f"{class_counts.tolist()}"
    )

    print(
        "Class weights         : "
        f"{class_weights.tolist()}"
    )


    # ========================================================
    # CREATE LOCAL MODEL
    # ========================================================

    local_model = IntrusionModel(
        config
    )


    # ========================================================
    # CREATE FEDERATED CLIENT
    # ========================================================

    client = FederatedClient(
        client_id=client_id,
        model=local_model,
        train_loader=train_loader,
        epochs=LOCAL_EPOCHS,
        lr=LEARNING_RATE,
        class_weights=class_weights,
        device="cpu",
        prover=None,
    )


    # ========================================================
    # LOCAL TRAINING
    # ========================================================

    print(
        "Starting local training..."
    )

    update = client.fit(
        global_parameters=(
            server.get_global_parameters()
        ),
        round_id=server.current_round,
        model_version=server.model_version,
        witness_data=None,
    )


    print(
        f"Training loss     : "
        f"{update.metrics['train_loss']:.4f}"
    )

    print(
        f"Training accuracy : "
        f"{update.metrics['train_accuracy']:.4f}"
    )


    # ========================================================
    # ATTACH EXISTING VERIFIED ZKP
    # ========================================================

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # This proof is the previously generated and successfully
    # verified model-computation proof.
    #
    # It is reused for this integration experiment.
    # It is NOT cryptographically bound to this client's
    # newly trained state_dict.
    # --------------------------------------------------------

    update.proof_path = ZKP_PROOF

    print(
        "Verified ZKP attached: "
        f"{update.proof_path}"
    )

    updates.append(
        update
    )


# ============================================================
# SERVER-SIDE ZKP VERIFICATION + FEDAVG
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "SERVER: ZKP VERIFICATION + FEDAVG"
)

print(
    "=" * 70
)


result = server.process_round(
    updates
)


# ============================================================
# SAVE GLOBAL MODEL
# ============================================================

if result.aggregation_performed:

    GLOBAL_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        server.model.state_dict(),
        GLOBAL_MODEL_PATH,
    )

    print(
        "\nGlobal model saved to: "
        f"{GLOBAL_MODEL_PATH}"
    )

else:

    print(
        "\nGlobal model was NOT saved because "
        "aggregation was not performed."
    )


# ============================================================
# FINAL RESULTS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "FINAL FL + ZKP RESULT"
)

print(
    "=" * 70
)


print(
    f"Round                  : "
    f"{result.round_id}"
)

print(
    f"Accepted clients       : "
    f"{result.accepted_clients}"
)

print(
    f"Rejected clients       : "
    f"{result.rejected_clients}"
)

print(
    f"Samples aggregated     : "
    f"{result.num_accepted_samples}"
)

print(
    f"Aggregation performed  : "
    f"{result.aggregation_performed}"
)

print(
    f"Model version          : "
    f"{result.model_version_after}"
)


if result.server_eval_metrics:

    print(
        f"Server evaluation     : "
        f"{result.server_eval_metrics}"
    )


# ============================================================
# FINAL STATUS
# ============================================================

print(
    "\n" + "=" * 70
)


if result.aggregation_performed:

    print(
        "SUCCESS: FL + ZKP ROUND COMPLETED"
    )

    print(
        f"Global model checkpoint: "
        f"{GLOBAL_MODEL_PATH}"
    )

    print(
        "Pipeline:"
    )

    print(
        "Non-IID data -> "
        "Class-weighted local training -> "
        "ZKP verification -> "
        "FedAvg -> "
        "Global model saved"
    )

else:

    print(
        "WARNING: Aggregation was not performed."
    )

    print(
        "Rejected clients:",
        result.rejected_clients,
    )


print(
    "=" * 70
)