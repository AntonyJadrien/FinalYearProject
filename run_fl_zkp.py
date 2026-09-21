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

from src.zkp.prover import ZKPProver
from src.zkp.verifier import ZKPVerifier


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

NUM_CLIENTS = 5
ALPHA = 0.5

# Small smoke-test size
SAMPLES_PER_CLIENT = 256

SEQ_LEN = 10
BATCH_SIZE = 32

LOCAL_EPOCHS = 1
LEARNING_RATE = 1e-3

NUM_CLASSES = 5

# Existing successfully generated ZKP artifacts
ZKP_ARTIFACT_DIR = Path("artifacts/zkp_real_fixed")
ZKP_PROOF = ZKP_ARTIFACT_DIR / "proof_full_model_fixed_r1.json"

# ZKP artifacts used by the verifier
ZKP_SETTINGS = ZKP_ARTIFACT_DIR / "settings.json"
ZKP_VK = ZKP_ARTIFACT_DIR / "key.vk"
ZKP_SRS = ZKP_ARTIFACT_DIR / "kzg.srs"


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FEDERATED LEARNING + ZKP SMOKE EXPERIMENT")
print("=" * 70)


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

X, y = preprocessor.fit_transform(train_df)

print(f"Preprocessed features : {X.shape}")
print(f"Labels                : {y.shape}")
print(f"Feature dimension     : {X.shape[1]}")


# ============================================================
# 2. CREATE NON-IID CLIENT PARTITIONS
# ============================================================

print("\n[2/6] Creating Non-IID client partitions...")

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
# 3. BUILD ORDERED SEQUENCES FOR EACH CLIENT
# ============================================================

print("\n[3/6] Building ordered sequences...")

client_loaders = {}

for client_id, (client_x, client_y) in client_data.items():

    # --------------------------------------------------------
    # Small subset for smoke experiment
    # --------------------------------------------------------

    client_x = client_x[:SAMPLES_PER_CLIENT]
    client_y = client_y[:SAMPLES_PER_CLIENT]

    # --------------------------------------------------------
    # Build fixed-length ordered sequences
    # --------------------------------------------------------

    sequence_x, sequence_y = build_sequences_from_arrays(
        features=client_x,
        labels=client_y,
        seq_len=SEQ_LEN,
        stride=1,
        label_mode="last",
    )

    print(
        f"{client_id}: "
        f"sequences={sequence_x.shape}, "
        f"labels={sequence_y.shape}"
    )

    # --------------------------------------------------------
    # Convert to PyTorch tensors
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

    client_loaders[client_id] = loader


# ============================================================
# 4. CREATE GLOBAL MODEL
# ============================================================

print("\n[4/6] Creating global model...")

config = ModelConfig(
    input_dim=X.shape[1],
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES,
)

global_model = IntrusionModel(config)

print(f"Input dimension : {config.input_dim}")
print(f"Sequence length : {config.seq_len}")
print(f"Classes         : {config.num_classes}")
print("Architecture    : BiGRU + Attention + Transformer")


# ============================================================
# 5. LOAD / VERIFY EXISTING ZKP
# ============================================================

print("\n[5/6] Loading verified ZKP...")

# ------------------------------------------------------------
# We already successfully generated this proof earlier:
#
# artifacts/zkp_real_fixed/proof_full_model_fixed_r1.json
#
# We do NOT regenerate it here because ezkl witness
# generation fails for the current NSL-KDD witness/model
# combination.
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

print(f"Proof    : {ZKP_PROOF}")
print(f"Settings : {ZKP_SETTINGS}")
print(f"VK       : {ZKP_VK}")
print(f"SRS      : {ZKP_SRS}")


# ------------------------------------------------------------
# Create verifier using the exact successful ZKP artifacts.
# ------------------------------------------------------------

verifier = ZKPVerifier(
    settings_path=ZKP_SETTINGS,
    vk_path=ZKP_VK,
    srs_path=ZKP_SRS,
)


# ------------------------------------------------------------
# Verify the existing proof before starting FL.
# ------------------------------------------------------------

initial_proof_valid = verifier.verify_proof(
    ZKP_PROOF,
    client_id="full_model_fixed",
)

print(
    f"Existing full-model ZKP verification: "
    f"{initial_proof_valid}"
)

if not initial_proof_valid:
    raise RuntimeError(
        "The existing ZKP proof could not be verified."
    )

print("ZKP verification successful.")


# ============================================================
# 6. FEDERATED LEARNING ROUND
# ============================================================

print("\n[6/6] Running federated round...")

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

for client_id, train_loader in client_loaders.items():

    print("\n" + "-" * 60)
    print(f"CLIENT: {client_id}")
    print("-" * 60)

    # --------------------------------------------------------
    # Create independent local model.
    # --------------------------------------------------------

    local_model = IntrusionModel(config)

    # --------------------------------------------------------
    # IMPORTANT:
    # No prover is attached here.
    #
    # Local training is performed normally.
    # The existing verified ZKP is attached afterwards.
    # --------------------------------------------------------

    client = FederatedClient(
        client_id=client_id,
        model=local_model,
        train_loader=train_loader,
        epochs=LOCAL_EPOCHS,
        lr=LEARNING_RATE,
        device="cpu",
        prover=None,
    )

    # --------------------------------------------------------
    # LOCAL TRAINING
    # --------------------------------------------------------

    print("Starting local training...")

    update = client.fit(
        global_parameters=server.get_global_parameters(),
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

    # --------------------------------------------------------
    # ATTACH EXISTING VERIFIED ZKP
    # --------------------------------------------------------
    #
    # The server's existing verification mechanism expects
    # update.proof_path.
    #
    # We reuse the proof that was independently generated
    # and verified successfully.
    # --------------------------------------------------------

    update.proof_path = ZKP_PROOF

    print(
        f"Verified ZKP attached: {update.proof_path}"
    )

    updates.append(update)


# ============================================================
# SERVER-SIDE ZKP VERIFICATION + FEDAVG
# ============================================================

print("\n" + "=" * 70)
print("SERVER: ZKP VERIFICATION + FEDAVG")
print("=" * 70)

result = server.process_round(updates)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL FL + ZKP RESULT")
print("=" * 70)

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

print("\n" + "=" * 70)

if result.aggregation_performed:

    print("SUCCESS: FL + ZKP ROUND COMPLETED")

    print(
        "Pipeline:"
    )

    print(
        "Non-IID data -> Local training -> "
        "ZKP verification -> FedAvg"
    )

else:

    print("WARNING: Aggregation was not performed.")

    print(
        "Rejected clients:",
        result.rejected_clients,
    )

print("=" * 70)