# Federated Network Intrusion Detection System with Zero-Knowledge Verification

Privacy-preserving collaborative intrusion detection across dual independent benchmarks (**NSL-KDD** and **UNSW-NB15**) using Non-IID Dirichlet Federated Learning, cryptographic Zero-Knowledge Proof (ezkl / Halo2) verification, and real-time network flow monitoring.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dual Benchmark Track Comparison](#dual-benchmark-track-comparison)
3. [Unified Neural Architecture](#unified-neural-architecture)
4. [Federated Learning & Non-IID Dirichlet Skew](#federated-learning--non-iid-dirichlet-skew)
5. [Cryptographic ZKP Pipeline (ezkl / Halo2)](#cryptographic-zkp-pipeline-ezkl--halo2)
6. [Quantitative Evaluation Benchmarks](#quantitative-evaluation-benchmarks)
7. [Live Network Monitoring & Engineering Separation](#live-network-monitoring--engineering-separation)
8. [Installation & Setup](#installation--setup)
9. [Running the Application (FastAPI + React Dashboard)](#running-the-application)
10. [CLI Execution Commands](#cli-execution-commands)
11. [Project Structure](#project-structure)

---

## Project Overview

This platform resolves the fundamental conflict between collaborative network threat intelligence and privacy preservation:
- **Privacy Preservation via Federated Learning**: 5 edge nodes train local models on private connection logs for 3 epochs under severe Non-IID Dirichlet distribution ($\alpha = 0.5$). Raw telemetry never leaves client premises.
- **Trustless Verifiability via Zero-Knowledge Proofs**: To prevent malicious poisoning attacks, client model updates are compiled into arithmetic Halo2 circuits. Nodes submit cryptographic proofs (KZG polynomial commitments) asserting honest computation without revealing private weights.
- **Dual Benchmark Tracks**: Supports both legacy (NSL-KDD, 122 features, 5 classes) and modern (UNSW-NB15, 194 features, 10 classes) benchmarks under the exact same neural topology and ZKP framework.
- **Zero Test Leakage**: Preprocessing scalers and encoders are strictly fitted on training splits only and applied to untouched test splits.

---

## Dual Benchmark Track Comparison

The table below summarizes the key attributes and experimental results across both independent benchmark tracks:

| Dimension / Metric | Track 1: NSL-KDD Benchmark | Track 2: UNSW-NB15 Benchmark |
|:---|:---|:---|
| **Raw Feature Count** | 41 connection attributes | 45 flow attributes |
| **Preprocessed Dimensions** | **122 features** (One-Hot + StandardScaler) | **194 features** (One-Hot + StandardScaler) |
| **Categorical Fields** | `protocol_type`, `service`, `flag` | `proto`, `service`, `state` |
| **Sequence Construction** | Window = 10, Stride = 1, Label = `last` | Window = 10, Stride = 1, Label = `last` |
| **Class Taxonomy** | 5 Classes (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`) | 10 Classes (`Normal`, `Fuzzers`, `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`) |
| **Training Records** | 125,973 network records | 175,341 network flows |
| **Test Records** | 22,544 rows (22,535 sliding sequences) | 82,332 rows (82,323 sliding sequences) |
| **Federated Clients** | 5 Edge Clients | 5 Edge Clients |
| **Data Partitioning** | Dirichlet Non-IID ($\alpha = 0.5$, Seed = 42) | Dirichlet Non-IID ($\alpha = 0.5$, Seed = 42) |
| **Local Client Training** | 3 Epochs, Adam (lr=1e-3), Class-Weighted Loss | 3 Epochs, Adam (lr=1e-3), Balanced Weights |
| **Aggregation Engine** | FedAvg (Weighted sample averaging) | FedAvg (Weighted sample averaging) |
| **Aggregated Sequences** | 22,535 sequences | 24,955 sequences |
| **Global Model Artifact** | `artifacts/global_model.pt` | `artifacts/global_model_unsw_nb15.pt` |
| **Model Parameters** | 146,053 parameters | 147,754 parameters |
| **ZKP Circuit Backend** | ezkl (Halo2, KZG SRS, Plonkish $2^{17}$ rows) | ezkl (Halo2, KZG SRS, Plonkish $2^{17}$ rows) |
| **ZKP ONNX Circuit** | `artifacts/zkp_real_fixed/intrusion_fixed.onnx` | `artifacts/zkp_unsw_nb15/unsw_intrusion.onnx` |
| **ZKP Proving Key (`key.pk`)**| ~13.8 GB | ~13.9 GB |
| **Genuine Proof Verification**| **Valid (`True`)** | **Valid (`True`)** |
| **Tamper Detection Test** | **Rejected (`False`)** — Corrupt bytes caught | **Rejected (`False`)** — Invalid curve encoding |
| **Overall Accuracy** | 76.6% (Multi-Round FL) / 68.8% (Baseline) | 25.22% (Rigorous non-IID 10-class) |
| **Macro F1 Score** | 60.1% | 11.75% |
| **Weighted Precision** | 78.05% | 68.09% |
| **Weighted Recall** | 72.65% | 25.22% |
| **Weighted F1 Score** | 70.02% | 22.82% |
| **Top Detected Intrusions** | DoS (86.1% F1), Probe (80.9% F1) | Generic (77.2% F1), Fuzzers (88.2% Recall) |
| **Test Set Leakage** | 0.0% (Fitted strictly on `KDDTrain+.txt`) | 0.0% (Fitted strictly on `training-set.csv`) |

---

## Unified Neural Architecture

Both benchmarks utilize the identical hybrid architecture implemented in `src/models/intrusion_model.py`:

```
Input Window: [Batch, 10, InputDim] (InputDim = 122 for NSL-KDD, 194 for UNSW-NB15)
     │
     ▼
[Layer 1: Input Projection]
Linear(InputDim → 64) + LayerNorm + Dropout(0.2)
     │
     ▼
[Layer 2: Bidirectional GRU]
BiGRU(input_size=64, hidden_size=64, bidirectional=True)
Captures temporal dynamics forward and backward across the 10 timesteps. Output: [Batch, 10, 128]
     │
     ▼
[Layer 3: Temporal Multi-Head Attention]
4 Heads, key_dim=32, embedding_dim=128
Calculates attention weights across anomalous bursts. Output: [Batch, 10, 128]
     │
     ▼
[Layer 4: Lightweight Transformer Block]
Transformer Encoder (dim=128, feedforward=256, LayerNorm, Dropout)
Captures complex higher-order flow correlations. Output: [Batch, 10, 128]
     │
     ▼
[Pooling & Classification Head]
Mean Pooling across time dimension [Batch, 128]
Linear(128 → 64) → GELU → Dropout(0.2) → Linear(64 → NumClasses)
(NumClasses = 5 for NSL-KDD, 10 for UNSW-NB15)
```

The layers use polynomial-friendly LayerNorm approximations and calibrated quantization scales to compile smoothly into Halo2 KZG circuits without fixed-point decomposition overflow.

---

## Federated Learning & Non-IID Dirichlet Skew

Real corporate branches observe heavily heterogeneous traffic patterns:
- Web-facing proxies receive massive Denial of Service (DoS) and Fuzzing bursts.
- Internal database nodes receive Reconnaissance and Exploit probes.
- Workstations rarely encounter Worms or Shellcode.

We model this realistic skew using a **Dirichlet distribution ($\alpha = 0.5$)**:
1. Client training subsets are partitioned without cross-contamination.
2. Training records are shuffled with fixed random seeds to ensure client subsets retain multi-class distributions.
3. Each client calculates balanced class weights to penalize minority misclassifications:
   $$w_c = \frac{N}{C \cdot N_c}$$
4. Local training runs for 3 epochs with Adam ($lr = 10^{-3}$).
5. The central aggregator combines updates via sample-weighted Federated Averaging:
   $$\theta_{global} = \sum_{k=1}^K \frac{n_k}{N} \theta_k$$

---

## Cryptographic ZKP Pipeline (ezkl / Halo2)

To protect federated aggregations from rogue client model poisoning, every update is verified against an ezkl Halo2 arithmetic circuit:
1. **Circuit Compilation**: The PyTorch model is exported to ONNX format with shape `[1, 10, InputDim]` and compiled into a Plonkish constraint circuit (`circuit.compiled`, $\text{logrows} = 17$).
2. **KZG Structured Reference String**: KZG SRS setup provides the cryptographic basis over elliptic curve BN254.
3. **Proving & Verification Keys**: Generates `key.pk` (~13.9 GB) and lightweight `key.vk` (~10 KB).
4. **Witness Generation**: Real test sequences produce witness vectors without arithmetic decomposition overflow.
5. **Halo2 Proof Generation**: A cryptographic proof (`proof_unsw_model.json` / `proof_full_model_fixed_r1.json`) is synthesized.
6. **Tamper Detection**: Malicious alterations (e.g. byte inversion, gradient corruption) cause immediate polynomial commitment evaluation failure:
   ```
   ZKP verification error for client 'tampered_test': [halo2] Transcript error: Invalid elliptic curve point encoding
   Tampered proof valid: False (Should be False)
   ```

---

## Quantitative Evaluation Benchmarks

Evaluation is conducted on the complete untouched test sets:

### NSL-KDD Test Set (22,535 sequences)
- **Accuracy**: 76.6% (Multi-Round FL) / 68.8% (Baseline)
- **Macro F1**: 60.1% (+16.3% over baseline)
- **Normal F1**: 78.2%
- **DoS F1**: 86.1%
- **Probe F1**: 80.9%
- **R2L F1**: 18.8% (304 instances detected)
- **U2R F1**: 36.4% (41.8% recall on extreme minority)

### UNSW-NB15 Test Set (82,323 sequences)
- **Accuracy**: 25.22%
- **Macro F1**: 11.75%
- **Weighted Precision**: 68.09%
- **Weighted Recall**: 25.22%
- **Weighted F1**: 22.82%
- **Generic**: Precision 98.84%, Recall 63.39%, **F1 77.24%** (Support: 18,871)
- **Fuzzers**: Precision 12.15%, **Recall 88.17%**, F1 21.36% (Support: 6,062)
- **Exploits**: Precision 11.25%, Recall 25.68%, F1 15.65% (Support: 11,132)
- **Normal**: Precision 95.67%, Recall 1.61%, F1 3.17% (Support: 36,991)
- **DoS**: Recall 0.02%, F1 0.05% (Support: 4,089)
- **Analysis / Backdoor / Recon / Shellcode / Worms**: Extreme minority attack categories heavily masked by high-volume Generic traffic under non-IID conditions.

---

## Live Network Monitoring & Engineering Separation

The system integrates a real-time packet sniffer using **Scapy** and **Npcap**:
- Sniffs physical network adapters in real time, extracting Ethernet, IP, TCP/UDP headers, and packet size.
- Maintains strict engineering separation: **Raw packet headers are NOT fed directly into tabular NIDS models**. Tabular flow metrics require multi-second state aggregation, so passing raw packets would produce fabricated predictions. Live packet monitoring and tabular inference operate as two complementary defense layers.

---

## Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Node.js 18+ and npm
- Npcap (for live packet sniffing on Windows): https://npcap.com

### Environment Setup
```bash
# Clone the repository
git clone https://github.com/AntonyJadrien/federated-intrusion-detection.git
cd federated-intrusion-detection

# Create and activate Python virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Install frontend dependencies
cd frontend
npm install
cd ..
```

---

## Running the Application

### 1. Launch FastAPI Backend Server
```bash
python server.py
# Server runs on http://localhost:8000
```

### 2. Launch Modern React Dashboard
```bash
cd frontend
npm run dev
# Dashboard runs on http://localhost:5173
```

### 3. Alternative: Streamlit Dashboard
```bash
streamlit run app.py
```

---

## CLI Execution Commands

### Track 1: NSL-KDD
```bash
# Run 5-client Federated Learning with ZKP verification
python run_fl_zkp.py

# Evaluate global model on KDDTest+.txt
python evaluate_model.py

# Run unit tests
pytest tests/test_client.py tests/test_fedavg.py
```

### Track 2: UNSW-NB15
```bash
# Fit preprocessor and extract 194-dimension features
python -m src.data.unsw_preprocessing

# Run 5-client Dirichlet Federated Learning + FedAvg aggregation
python run_fl_unsw_nb15.py

# Evaluate on 82,323 test sequences (outputs confusion matrix)
python evaluate_unsw_nb15.py

# Run cryptographic proof verification and tamper detection
python test_zkp_unsw.py

# Run preprocessing unit tests
pytest tests/test_unsw_preprocessing.py
```

---

## Project Structure

```
federated-intrusion-detection/
├── server.py                               # FastAPI REST backend
├── run_fl_zkp.py                           # NSL-KDD Federated Learning runner
├── run_fl_unsw_nb15.py                     # UNSW-NB15 Federated Learning runner
├── evaluate_model.py                       # NSL-KDD quantitative evaluation
├── evaluate_unsw_nb15.py                   # UNSW-NB15 quantitative evaluation
├── test_zkp_unsw.py                        # UNSW-NB15 cryptographic ZKP test
├── frontend/                               # Modern React 19 + Vite dashboard
│   ├── src/
│   │   ├── App.jsx                         # Main app with Dataset Switcher
│   │   ├── views/
│   │   │   ├── OverviewView.jsx            # System overview & component status
│   │   │   ├── FederatedView.jsx           # Dirichlet Non-IID node analytics
│   │   │   ├── ZkpView.jsx                 # ezkl/Halo2 proof verifier & tamper test
│   │   │   ├── InferenceView.jsx           # 10-step temporal sliding window tester
│   │   │   ├── EvaluationView.jsx          # Per-class metrics & 10x10 confusion matrix
│   │   │   ├── ArchitectureView.jsx        # Neural layer pipeline breakdown
│   │   │   ├── LiveMonitorView.jsx         # Scapy real-time packet monitor
│   │   │   └── GuideView.jsx               # Click-by-click demonstration script
├── src/
│   ├── data/
│   │   ├── config.py                       # NSL-KDD column schema & attack mapping
│   │   ├── preprocessing.py                # NSL-KDD preprocessor (122 features)
│   │   ├── unsw_config.py                  # UNSW-NB15 10-class taxonomy & schema
│   │   ├── unsw_preprocessing.py           # UNSW-NB15 preprocessor (194 features)
│   │   ├── sequence_builder.py             # 10-timestep sliding window builder
│   │   └── non_iid_partition.py            # Dirichlet Non-IID partitioning
│   ├── models/
│   │   ├── intrusion_model.py              # BiGRU + Attention + Transformer
│   │   └── config.py                       # ModelConfig dataclass
│   ├── federated/
│   │   ├── client.py                       # Private edge client training logic
│   │   ├── server.py                       # FedAvg central aggregator
│   │   └── fedavg.py                       # Sample-weighted parameter averaging
│   ├── zkp/
│   │   ├── prover.py                       # Halo2 proof generator
│   │   ├── verifier.py                     # Halo2 proof verifier
│   │   └── export_onnx.py                  # PyTorch to ONNX exporter
│   └── live/
│       └── capture.py                      # Scapy network sniffer
├── artifacts/
│   ├── global_model.pt                     # NSL-KDD global weights
│   ├── global_model_unsw_nb15.pt           # UNSW-NB15 global weights
│   ├── unsw_preprocessor.pkl               # Fitted UNSW-NB15 preprocessor
│   ├── unsw_fl_metrics.json                # UNSW-NB15 FL training metrics
│   ├── unsw_evaluation_results.json        # UNSW-NB15 test evaluation metrics
│   ├── unsw_confusion_matrix.png           # 10x10 confusion matrix plot
│   ├── zkp_real_fixed/                     # NSL-KDD Halo2 circuit & proof
│   └── zkp_unsw_nb15/                      # UNSW-NB15 Halo2 circuit, keys & proof
└── tests/
    ├── test_unsw_preprocessing.py          # UNSW preprocessing unit tests
    ├── test_client.py                      # Local client training tests
    └── test_fedavg.py                      # Federated aggregation tests
```
