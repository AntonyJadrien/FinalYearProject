"""NSL-KDD data ingestion, validation, cleaning, encoding, and scaling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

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


def load_nsl_kdd(
    path: str | Path,
    expected_num_columns: int = 43,
) -> pd.DataFrame:
    """Load raw NSL-KDD dataset from TXT or CSV file into a validated DataFrame.

    Args:
        path: Filesystem path to the NSL-KDD file (e.g. KDDTrain+.txt).
        expected_num_columns: Expected column count (43 in raw NSL-KDD files).

    Returns:
        Structured pandas DataFrame with canonical column names.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If file is empty or rows contain an unexpected column count.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"NSL-KDD dataset file not found at: {file_path}")

    # Inspect first line to verify file is non-empty
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
        if not first_line.strip():
            raise ValueError(f"NSL-KDD file is empty: {file_path}")

    # Read CSV without header to validate actual column count
    df = pd.read_csv(
        file_path,
        header=None,
        sep=",",
        skipinitialspace=True,
    )

    if df.shape[1] != expected_num_columns:
        raise ValueError(
            f"Schema mismatch in {file_path.name}: expected {expected_num_columns} "
            f"columns, got {df.shape[1]} columns."
        )

    if expected_num_columns == 43:
        df.columns = list(NSL_KDD_COLUMNS)

    # Clean whitespace for object/string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    return df


def save_as_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Save a DataFrame to CSV, ensuring parent directories exist.

    Args:
        df: DataFrame to save.
        path: Target file path.

    Returns:
        Path of the saved file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def generate_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a data quality report for an NSL-KDD DataFrame.

    Reports:
    - Row and column counts
    - Column names and data types
    - Missing values count and duplicate row count
    - Class distribution (raw attack types and 5-class categories)
    - Detection of unknown labels
    """
    missing_per_col = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    report: dict[str, Any] = {
        "num_rows": len(df),
        "num_columns": df.shape[1],
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing_values": total_missing,
        "missing_per_column": missing_per_col,
        "duplicate_rows": duplicate_rows,
        "malformed_rows_count": 0,
        "unknown_labels": [],
        "raw_label_distribution": {},
        "five_class_distribution": {},
    }

    if TARGET_COLUMN in df.columns:
        raw_counts = df[TARGET_COLUMN].value_counts().to_dict()
        report["raw_label_distribution"] = raw_counts

        # Check for unknown labels
        unknowns = [lbl for lbl in raw_counts.keys() if lbl not in ATTACK_TO_CLASS]
        report["unknown_labels"] = unknowns

        # 5-class breakdown
        five_class_counts: dict[str, int] = {
            CLASS_NAMES[i]: 0 for i in range(5)
        }
        for lbl, count in raw_counts.items():
            if lbl in ATTACK_TO_CLASS:
                cls_idx = ATTACK_TO_CLASS[lbl]
                cls_name = CLASS_NAMES[cls_idx]
                five_class_counts[cls_name] += count
            else:
                five_class_counts[f"Unknown ({lbl})"] = count

        report["five_class_distribution"] = five_class_counts

    return report


def map_attack_labels(
    labels: pd.Series | np.ndarray | list[str],
) -> np.ndarray:
    """Map string attack names to the 5 standard integer classes (0–4).

    0: Normal
    1: DoS
    2: Probe
    3: R2L
    4: U2R

    Args:
        labels: Iterable of string attack labels.

    Returns:
        1D NumPy array of np.int64 labels in range [0..4].

    Raises:
        ValueError: If any unknown attack label is encountered.
    """
    if isinstance(labels, pd.Series):
        label_list = labels.tolist()
    elif isinstance(labels, np.ndarray):
        label_list = labels.tolist()
    else:
        label_list = list(labels)

    unknowns = set(lbl for lbl in label_list if lbl not in ATTACK_TO_CLASS)
    if unknowns:
        raise ValueError(
            f"Found {len(unknowns)} unknown attack labels: {sorted(list(unknowns))}. "
            f"Labels must be defined in ATTACK_TO_CLASS."
        )

    mapped = [ATTACK_TO_CLASS[lbl] for lbl in label_list]
    return np.array(mapped, dtype=np.int64)


class NSLDataPreprocessor:
    """Reproducible preprocessor for NSL-KDD network intrusion data.

    Prevents data leakage by fitting encoders and scalers exclusively
    on training data, then transforming test, validation, or client data.

    Attributes:
        config: DataConfig containing pipeline parameters.
        categorical_cols: List of categorical feature names.
        numerical_cols: List of numerical feature names.
        is_fitted: Boolean flag indicating if preprocessor has been fitted.
    """

    def __init__(
        self,
        config: DataConfig | None = None,
        categorical_encoding: Literal["onehot", "ordinal"] | None = None,
        scaler_type: Literal["standard", "minmax"] | None = None,
    ) -> None:
        self.config = config or DataConfig()
        if categorical_encoding is not None:
            self.config.categorical_encoding = categorical_encoding
        if scaler_type is not None:
            self.config.scaler_type = scaler_type

        self.categorical_cols = list(CATEGORICAL_COLUMNS)
        self.numerical_cols = list(NUMERICAL_COLUMNS)

        # Categorical encoder
        if self.config.categorical_encoding == "onehot":
            self.cat_encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32,
            )
        else:
            self.cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.float32,
            )

        # Numerical scaler
        if self.config.scaler_type == "minmax":
            self.num_scaler = MinMaxScaler()
        else:
            self.num_scaler = StandardScaler()

        self.is_fitted: bool = False
        self._feature_names: list[str] = []
        self._feature_dim: int = 0

    @property
    def feature_dim(self) -> int:
        """Total number of transformed features F per record."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted yet.")
        return self._feature_dim

    @property
    def feature_names(self) -> list[str]:
        """Names of all transformed features."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted yet.")
        return list(self._feature_names)

    def fit(self, train_df: pd.DataFrame) -> NSLDataPreprocessor:
        """Fit categorical encoders and numerical scalers on training data only.

        Args:
            train_df: Raw or loaded KDDTrain+ DataFrame.

        Returns:
            self: Fitted preprocessor.
        """
        # Fit categorical encoder
        cat_data = train_df[self.categorical_cols].astype(str)
        self.cat_encoder.fit(cat_data)

        if self.config.categorical_encoding == "onehot":
            cat_feature_names = list(
                self.cat_encoder.get_feature_names_out(self.categorical_cols)
            )
        else:
            cat_feature_names = list(self.categorical_cols)

        # Fit numerical scaler
        num_data = train_df[self.numerical_cols].astype(np.float64)
        self.num_scaler.fit(num_data)
        num_feature_names = list(self.numerical_cols)

        self._feature_names = cat_feature_names + num_feature_names
        self._feature_dim = len(self._feature_names)
        self.is_fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform network records into normalized features and mapped labels.

        Args:
            df: DataFrame containing the NSL-KDD records.

        Returns:
            Tuple of:
                X: 2D float32 array of shape [N, F].
                y: 1D int64 array of shape [N] with labels in [0..4].
        """
        if not self.is_fitted:
            raise RuntimeError("Must call fit() before transform().")

        # Encode categorical features
        cat_data = df[self.categorical_cols].astype(str)
        cat_encoded = self.cat_encoder.transform(cat_data).astype(np.float32)

        # Scale numerical features
        num_data = df[self.numerical_cols].astype(np.float64)
        num_scaled = self.num_scaler.transform(num_data).astype(np.float32)

        # Concatenate features horizontally
        features = np.hstack([cat_encoded, num_scaled]).astype(np.float32)

        # Map labels
        if TARGET_COLUMN in df.columns:
            labels = map_attack_labels(df[TARGET_COLUMN])
        else:
            labels = np.zeros(len(df), dtype=np.int64)

        return features, labels

    def fit_transform(
        self,
        train_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit on train_df and transform in a single call."""
        return self.fit(train_df).transform(train_df)
