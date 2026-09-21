"""Data preprocessing, sequence generation, and Non-IID partitioning module."""

from src.data.config import (
    ATTACK_TO_CLASS,
    CATEGORICAL_COLUMNS,
    CLASS_NAMES,
    DIFFICULTY_COLUMN,
    NSL_KDD_COLUMNS,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
    DataConfig,
)
from src.data.dataset import (
    NSLSequenceDataset,
    create_client_dataloaders,
    create_dataloader,
    prepare_federated_pipeline,
)
from src.data.non_iid_partition import (
    NonIIDPartitioner,
    compute_client_class_distribution,
    partition_non_iid,
)
from src.data.preprocessing import (
    NSLDataPreprocessor,
    generate_data_quality_report,
    load_nsl_kdd,
    map_attack_labels,
    save_as_csv,
)
from src.data.sequence_builder import (
    SequenceBuilder,
    build_client_sequences,
    build_sequences_from_arrays,
)

__all__ = [
    "ATTACK_TO_CLASS",
    "CATEGORICAL_COLUMNS",
    "CLASS_NAMES",
    "DIFFICULTY_COLUMN",
    "DataConfig",
    "NSLDataPreprocessor",
    "NSLSequenceDataset",
    "NSL_KDD_COLUMNS",
    "NUMERICAL_COLUMNS",
    "NonIIDPartitioner",
    "SequenceBuilder",
    "TARGET_COLUMN",
    "build_client_sequences",
    "build_sequences_from_arrays",
    "compute_client_class_distribution",
    "create_client_dataloaders",
    "create_dataloader",
    "generate_data_quality_report",
    "load_nsl_kdd",
    "map_attack_labels",
    "partition_non_iid",
    "prepare_federated_pipeline",
    "save_as_csv",
]
