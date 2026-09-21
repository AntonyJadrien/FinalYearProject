# NSL-KDD Data Preprocessing & Non-IID Client Pipeline Documentation

## 1. NSL-KDD Input Files
The data pipeline consumes the official NSL-KDD intrusion detection benchmark files:
- **Primary Training File**: `data/raw/KDDTrain+.txt` (125,973 connection records)
- **Primary Test File**: `data/raw/KDDTest+.txt` (22,544 connection records)
- **Optional Subsets (Available in Archive)**: `KDDTrain+_20Percent.txt`, `KDDTest-21.txt` (not used by default).

Raw dataset files are stored locally under `data/raw/` and excluded from version control via `.gitignore`.

---

## 2. Raw Data Format
- Comma-separated values without header lines.
- Exactly **43 columns per record**:
  - Columns 0 to 40 (41 features): Network traffic attributes.
  - Column 41 (Target): Attack label string (e.g. `normal`, `neptune`, `satan`).
  - Column 42 (Difficulty Score): Integer prediction difficulty level (e.g. 21, 18). Dropped from modeling to prevent label leakage.
- Data integrity: 0 missing/null values, 0 duplicate records.

---

## 3. Feature Names
The canonical 43-column schema defined in `src/data/config.py`:
```text
 0: duration                   15: num_root                   30: srv_diff_host_rate
 1: protocol_type (cat)        16: num_file_creations         31: dst_host_count
 2: service (cat)              17: num_shells                 32: dst_host_srv_count
 3: flag (cat)                 18: num_access_files           33: dst_host_same_srv_rate
 4: src_bytes                  19: num_outbound_cmds          34: dst_host_diff_srv_rate
 5: dst_bytes                  20: is_host_login              35: dst_host_same_src_port_rate
 6: land                       21: is_guest_login             36: dst_host_srv_diff_host_rate
 7: wrong_fragment             22: count                      37: dst_host_serror_rate
 8: urgent                     23: srv_count                  38: dst_host_srv_serror_rate
 9: hot                        24: serror_rate                39: dst_host_rerror_rate
10: num_failed_logins          25: srv_serror_rate            40: dst_host_srv_rerror_rate
11: logged_in                  26: rerror_rate                41: label (target string)
12: num_compromised            27: srv_rerror_rate            42: difficulty_level (metadata)
13: root_shell                 28: same_srv_rate
14: su_attempted               29: diff_srv_rate
```

---

## 4. Categorical Features
Three features represent symbolic network protocol metadata:
1. `protocol_type`: 3 distinct categories (`tcp`, `udp`, `icmp`).
2. `service`: 70 distinct network application services in training set (`http`, `private`, `smtp`, `ftp_data`, etc.).
3. `flag`: 11 distinct connection status flags (`SF`, `S0`, `REJ`, `RSTO`, etc.).

---

## 5. Numerical Features
38 continuous and discrete connection metrics:
- Connection duration and traffic volumes (`duration`, `src_bytes`, `dst_bytes`).
- Land attack and login indicators (`land`, `logged_in`, `root_shell`, etc.).
- Window connection counts and error rate statistics (`count`, `srv_count`, `serror_rate`, `same_srv_rate`, `dst_host_*`).

---

## 6. Preprocessing Steps
1. **Schema Validation & Cleaning**: `load_nsl_kdd()` validates that exactly 43 columns exist and strips surrounding whitespace from string columns.
2. **Leakage Prevention**: All encoders and scalers are fitted **strictly** on `KDDTrain+` data. Transformations on test/validation data use parameters computed solely from training data.
3. **Categorical Encoding**:
   - `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` produces 84 binary features (3 protocol + 70 service + 11 flag).
   - Optional `OrdinalEncoder(unknown_value=-1)` produces 3 integer features (for $F=41$ backward compatibility).
4. **Numerical Scaling**:
   - `StandardScaler()` standardizes all 38 numerical features to zero mean and unit variance.
5. **Feature Matrix Construction**: Concatenates encoded categorical columns with standardized numerical columns into a single contiguous `np.float32` array.

---

## 7. Label Mapping (5-Class Taxonomy)
NSL-KDD attack types are grouped into the standard 5-class taxonomy (`ATTACK_TO_CLASS` in `src/data/config.py`):

| Class ID | Category Name | Description | Included Attack Types (Train + Test) |
|---|---|---|---|
| **0** | **Normal** | Benign network traffic | `normal` |
| **1** | **DoS** | Denial of Service | `back`, `land`, `neptune`, `pod`, `smurf`, `teardrop`, `apache2`, `udpstorm`, `processtable`, `mailbomb` |
| **2** | **Probe** | Network surveillance/scanning | `ipsweep`, `nmap`, `portsweep`, `satan`, `mscan`, `saint` |
| **3** | **R2L** | Unauthorized Remote-to-Local access | `ftp_write`, `guess_passwd`, `imap`, `multihop`, `phf`, `spy`, `warezclient`, `warezmaster`, `sendmail`, `named`, `snmpgetattack`, `snmpguess`, `xlock`, `xsnoop`, `httptunnel`, `worm` |
| **4** | **U2R** | Unauthorized User-to-Root privilege escalation | `buffer_overflow`, `loadmodule`, `perl`, `rootkit`, `ps`, `xterm`, `sqlattack` |

*Note*: 17 attack types in `KDDTest+` are zero-day / novel attacks not found in `KDDTrain+`. Our taxonomy maps all 39 distinct attack names across both sets without error. Any unknown label encountered during inference immediately raises a clear `ValueError`.

---

## 8. Sequence Construction Assumption
- **Tabular to Sequence**: NSL-KDD consists of individual connection records. Connection features $[f_1, \dots, f_F]$ are **not** treated as a temporal sequence.
- **Ordered Sliding Window**: Sequences of successive connection records $[r_t, r_{t+1}, \dots, r_{t+L-1}]$ are constructed using a sliding window.
- **Chronological Stream Assumption**: Records are processed in their logged arrival order within each client partition.
- **Label Assignment**: The target label for window $[r_t, \dots, r_{t+L-1}]$ is set to the class of the **final connection record** $r_{t+L-1}$ (`label_mode='last'`). This models real-time intrusion detection on the incoming network event given preceding connection context.
- **Strict Boundary Isolation**: Sequences are constructed **after** data partitioning and **strictly within** each isolated client partition. No sequence ever spans across client boundaries or crosses between train and test sets.

---

## 9. Sequence Length ($L$)
- Default: $L = 10$ time steps (configurable via `DataConfig.sequence_length`).
- Stride: $S = 1$ for dense sliding window (or $S = L$ for non-overlapping windows).
- Tail records $< L$ are discarded to maintain uniform batch dimensions without artificial zero-padding.

---

## 10. Feature Dimension ($F$)
- **One-Hot Mode (Default)**: $F = 122$ ($84$ one-hot categorical features $+ 38$ scaled numerical features).
- **Ordinal Mode**: $F = 41$ ($3$ ordinal categorical features $+ 38$ scaled numerical features).

---

## 11. Train / Validation / Test Separation
- **Train Set**: Derived from `KDDTrain+.txt` ($125,973$ records).
- **Global Validation Set**: Stratified split of $10\%$ from `KDDTrain+` (`val_ratio=0.1`, `seed=42`) used for server-side evaluation.
- **Isolated Test Set**: Derived solely from `KDDTest+.txt` ($22,544$ records), reserved for final evaluation.

---

## 12. Non-IID Partitioning Strategy
- **Dirichlet Distribution Allocation**:
  For each class $c \in \{0, 1, 2, 3, 4\}$, client proportions are sampled from $\text{Dirichlet}(\alpha \cdot \mathbf{1}_K)$ where $K$ is the number of clients.
- **Parameter $\alpha$**: Default $\alpha = 0.5$ induces strong, realistic Non-IID heterogeneity (e.g. Client 1 has high DoS, Client 2 has high Probe, Client 3 has high Normal).
- **Sample Ordering**: Record indices assigned to each client are sorted chronologically before sequence construction.

---

## 13. Number of Clients ($K$)
- Default: $K = 5$ simulated federated clients (`DataConfig.num_clients = 5`).
- Configurable to any positive integer.

---

## 14. Client Class Distributions
Class distributions per client are measurable and reported via `compute_client_class_distribution()`:
```python
from src.data import compute_client_class_distribution

summary_df = compute_client_class_distribution(client_data, num_classes=5)
# Displays: client_id, total_samples, Normal_pct, DoS_pct, Probe_pct, R2L_pct, U2R_pct
```

---

## 15. Random Seeds & Reproducibility
- All random processes (data shuffling, train/val split, Dirichlet sampling) are seeded via `DataConfig.seed = 42` using NumPy's `default_rng(seed)` and scikit-learn's `random_state`.
- Re-running the pipeline with the same configuration produces identical arrays and DataLoader batches.

---

## 16. DataLoader Interface
- Each DataLoader batch yields:
  ```python
  batch_x, batch_y = next(iter(dataloader))
  # batch_x: torch.Tensor of shape [B, L, F], dtype=torch.float32
  # batch_y: torch.Tensor of shape [B], dtype=torch.int64
  ```
- Batch size $B$: Default $B = 32$ (configurable via `DataConfig.batch_size`).
- Individual sample shape from `NSLSequenceDataset`:
  - $x_i \in \mathbb{R}^{L \times F}$
  - $y_i \in \{0, 1, 2, 3, 4\}$

---

## 17. Known Limitations
1. **Synthetic Connection Ordering**: NSL-KDD is connection-level tabular data rather than raw packet captures with explicit microsecond timestamps. Sequential windows represent connection-log ordering.
2. **Extreme Class Imbalance**: U2R represents $0.04\%$ of training data ($52$ samples). Dirichlet partitioning distributes these rare attacks across clients with small counts.
3. **Novel Test Attacks**: `KDDTest+` contains 17 attack types not seen in `KDDTrain+`. Models must generalize across attack variations within each family.

---

## 18. Integration Instructions for Federated Learning (Person 1)
Person 1's `FederatedClient` and `FederatedServer` consume the DataLoaders directly without modifying FL code:
```python
from src.data import DataConfig, prepare_federated_pipeline
from src.federated.client import FederatedClient
from src.federated.server import FederatedServer

# 1. Initialize data pipeline
config = DataConfig(num_clients=5, sequence_length=10, batch_size=32)
data = prepare_federated_pipeline(config)

client_train_loaders = data["client_train_loaders"]  # {"client_1": loader, ...}
val_loader = data["val_loader"]                      # Server evaluation loader
test_loader = data["test_loader"]                    # Final test loader

# 2. Instantiate FL clients
clients = [
    FederatedClient(
        client_id=f"client_{i}",
        model=local_model,
        train_loader=client_train_loaders[f"client_{i}"],
        epochs=1,
    )
    for i in range(1, 6)
]

# 3. Instantiate FL Server
server = FederatedServer(
    model=global_model,
    eval_loader=val_loader,
    min_clients_for_aggregation=3,
)
```

---

## 19. Integration Instructions for Model (Person 2)
Person 2's BiGRU + Attention + Transformer model consumes batches of shape $[B, L, F]$ and outputs logits of shape $[B, 5]$:
```python
import torch

# Input tensor shape: [Batch, Sequence_Length, Feature_Dimension]
# e.g., [32, 10, 122]
logits = model(batch_x)

assert logits.shape == (batch_x.size(0), 5)  # 5 classes
loss = criterion(logits, batch_y)
```
- To match models expecting $F = 41$: initialize `DataConfig(categorical_encoding="ordinal")`.
- To match models expecting $F = 122$: initialize `DataConfig(categorical_encoding="onehot")` (default).
