"""Configuration and schema definitions for UNSW-NB15 data processing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# UNSW-NB15 Column Definitions (45 columns in predefined train/test CSVs)
# ---------------------------------------------------------------------------
UNSW_COLUMNS: List[str] = [
    "id",
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
    "attack_cat",
    "label",
]

CATEGORICAL_COLUMNS: List[str] = [
    "proto",
    "service",
    "state",
]

TARGET_COLUMN: str = "attack_cat"
BINARY_TARGET_COLUMN: str = "label"
METADATA_COLUMNS: List[str] = ["id", "label"]

NUMERICAL_COLUMNS: List[str] = [
    col
    for col in UNSW_COLUMNS
    if col not in CATEGORICAL_COLUMNS and col not in (TARGET_COLUMN, BINARY_TARGET_COLUMN, "id")
]

# ---------------------------------------------------------------------------
# 10-Class Attack Taxonomy Mapping
# 0: Normal
# 1: Fuzzers
# 2: Analysis
# 3: Backdoors (data has "Backdoor")
# 4: DoS
# 5: Exploits
# 6: Generic
# 7: Reconnaissance
# 8: Shellcode
# 9: Worms
# ---------------------------------------------------------------------------
UNSW_CLASS_NAMES: Dict[int, str] = {
    0: "Normal",
    1: "Fuzzers",
    2: "Analysis",
    3: "Backdoor",
    4: "DoS",
    5: "Exploits",
    6: "Generic",
    7: "Reconnaissance",
    8: "Shellcode",
    9: "Worms",
}

UNSW_ATTACK_TO_CLASS: Dict[str, int] = {
    "normal": 0,
    "fuzzers": 1,
    "fuzzer": 1,
    "analysis": 2,
    "backdoor": 3,
    "backdoors": 3,
    "dos": 4,
    "exploits": 5,
    "exploit": 5,
    "generic": 6,
    "reconnaissance": 7,
    "shellcode": 8,
    "worms": 9,
    "worm": 9,
}

UNSW_NUM_CLASSES: int = len(UNSW_CLASS_NAMES)
