"""Configuration and schema definitions for NSL-KDD data processing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# NSL-KDD Column Definitions (43 columns in raw KDDTrain+.txt / KDDTest+.txt)
# ---------------------------------------------------------------------------
NSL_KDD_COLUMNS: list[str] = [
    # 41 connection features
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    # Target and metadata
    "label",
    "difficulty_level",
]

CATEGORICAL_COLUMNS: list[str] = [
    "protocol_type",
    "service",
    "flag",
]

TARGET_COLUMN: str = "label"
DIFFICULTY_COLUMN: str = "difficulty_level"

NUMERICAL_COLUMNS: list[str] = [
    col
    for col in NSL_KDD_COLUMNS
    if col not in CATEGORICAL_COLUMNS and col not in (TARGET_COLUMN, DIFFICULTY_COLUMN)
]

# ---------------------------------------------------------------------------
# 5-Class Attack Taxonomy Mapping
# 0: Normal, 1: DoS, 2: Probe, 3: R2L, 4: U2R
# Covers all 23 train types + 17 novel test types found in NSL-KDD
# ---------------------------------------------------------------------------
ATTACK_TO_CLASS: dict[str, int] = {
    # Class 0: Normal
    "normal": 0,
    # Class 1: Denial of Service (DoS)
    "back": 1,
    "land": 1,
    "neptune": 1,
    "pod": 1,
    "smurf": 1,
    "teardrop": 1,
    "apache2": 1,
    "udpstorm": 1,
    "processtable": 1,
    "mailbomb": 1,
    # Class 2: Surveillance and Probing (Probe)
    "ipsweep": 2,
    "nmap": 2,
    "portsweep": 2,
    "satan": 2,
    "mscan": 2,
    "saint": 2,
    # Class 3: Remote to Local (R2L)
    "ftp_write": 3,
    "guess_passwd": 3,
    "imap": 3,
    "multihop": 3,
    "phf": 3,
    "spy": 3,
    "warezclient": 3,
    "warezmaster": 3,
    "sendmail": 3,
    "named": 3,
    "snmpgetattack": 3,
    "snmpguess": 3,
    "xlock": 3,
    "xsnoop": 3,
    "httptunnel": 3,
    "worm": 3,
    # Class 4: User to Root (U2R)
    "buffer_overflow": 4,
    "loadmodule": 4,
    "perl": 4,
    "rootkit": 4,
    "ps": 4,
    "xterm": 4,
    "sqlattack": 4,
}

CLASS_NAMES: dict[int, str] = {
    0: "Normal",
    1: "DoS",
    2: "Probe",
    3: "R2L",
    4: "U2R",
}


@dataclass
class DataConfig:
    """Centralized configuration for NSL-KDD data processing and partitioning."""

    raw_train_path: Path = field(
        default_factory=lambda: Path("data/raw/KDDTrain+.txt")
    )
    raw_test_path: Path = field(
        default_factory=lambda: Path("data/raw/KDDTest+.txt")
    )
    processed_dir: Path = field(default_factory=lambda: Path("data/processed"))

    # Sequence configuration
    sequence_length: int = 10
    stride: int = 1
    label_mode: Literal["last", "majority"] = "last"

    # Preprocessing configuration
    categorical_encoding: Literal["onehot", "ordinal"] = "onehot"
    scaler_type: Literal["standard", "minmax"] = "standard"
    drop_difficulty: bool = True

    # Federated / Non-IID configuration
    num_classes: int = 5
    num_clients: int = 5
    dirichlet_alpha: float = 0.5
    val_ratio: float = 0.1
    batch_size: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        self.raw_train_path = Path(self.raw_train_path)
        self.raw_test_path = Path(self.raw_test_path)
        self.processed_dir = Path(self.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
