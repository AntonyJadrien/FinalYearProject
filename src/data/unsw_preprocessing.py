"""UNSW-NB15 data ingestion, validation, cleaning, encoding, and scaling."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.unsw_config import (
    CATEGORICAL_COLUMNS,
    METADATA_COLUMNS,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
    UNSW_ATTACK_TO_CLASS,
    UNSW_CLASS_NAMES,
    UNSW_COLUMNS,
    UNSW_NUM_CLASSES,
)


def load_unsw_nb15(path: str | Path) -> pd.DataFrame:
    """Load UNSW-NB15 dataset CSV into a validated DataFrame.

    Args:
        path: Path to UNSW-NB15 CSV file.

    Returns:
        pd.DataFrame: Cleaned DataFrame with whitespace stripped on strings.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"UNSW-NB15 dataset file not found at: {file_path}")

    df = pd.read_csv(file_path, low_memory=False)

    # Clean whitespace on string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    return df


class UNSWDataPreprocessor:
    """Preprocessor pipeline for UNSW-NB15 network flow records.

    Ensures zero data leakage by fitting encoders and scalers strictly
    on training data, then transforming test data using the fitted parameters.

    Attributes:
        scaler: StandardScaler for 39 numerical features.
        encoder: OneHotEncoder for 3 categorical features (proto, service, state).
        num_features: List of numerical column names.
        cat_features: List of categorical column names.
        feature_dimension: Total processed feature dimension F (e.g. 194).
        is_fitted: Boolean indicating if preprocessor has been fitted.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.num_features = list(NUMERICAL_COLUMNS)
        self.cat_features = list(CATEGORICAL_COLUMNS)
        self.feature_dimension: Optional[int] = None
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> UNSWDataPreprocessor:
        """Fit scaler on numerical features and OneHotEncoder on categorical features.

        Args:
            train_df: Training DataFrame containing UNSW-NB15 columns.

        Returns:
            self: Fitted preprocessor.
        """
        # 1. Clean whitespace
        df = train_df.copy()
        for col in self.cat_features:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()

        # 2. Fit numerical scaler
        num_data = df[self.num_features].astype(np.float32).values
        # Replace any inf or nan with 0.0
        num_data = np.nan_to_num(num_data, nan=0.0, posinf=0.0, neginf=0.0)
        self.scaler.fit(num_data)

        # 3. Fit categorical encoder
        cat_data = df[self.cat_features].values
        self.encoder.fit(cat_data)

        # 4. Record output feature dimension
        encoded_cat_dim = self.encoder.get_feature_names_out().shape[0]
        self.feature_dimension = len(self.num_features) + encoded_cat_dim
        self.is_fitted = True

        return self

    def transform(
        self,
        df: pd.DataFrame,
        has_labels: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform data using fitted scaler and encoder.

        Args:
            df: DataFrame to transform.
            has_labels: If True and target column is present, returns target label array.

        Returns:
            Tuple[np.ndarray, Optional[np.ndarray]]:
                - features: [N, feature_dimension] float32 array
                - labels: [N] int64 array of class indices 0..9 (or None)
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted on training data before transform.")

        df_work = df.copy()

        # Clean categorical columns
        for col in self.cat_features:
            if col in df_work.columns:
                df_work[col] = df_work[col].astype(str).str.strip().str.lower()

        # Scale numerical features
        num_data = df_work[self.num_features].astype(np.float32).values
        num_data = np.nan_to_num(num_data, nan=0.0, posinf=0.0, neginf=0.0)
        scaled_num = self.scaler.transform(num_data).astype(np.float32)

        # Encode categorical features (unseen categories encoded as zeros)
        cat_data = df_work[self.cat_features].values
        encoded_cat = self.encoder.transform(cat_data).astype(np.float32)

        # Concatenate into full feature matrix: [N, 194]
        features = np.concatenate([scaled_num, encoded_cat], axis=1).astype(np.float32)

        labels: Optional[np.ndarray] = None
        if has_labels and TARGET_COLUMN in df_work.columns:
            raw_labels = df_work[TARGET_COLUMN].astype(str).str.strip().str.lower().values
            mapped = np.array(
                [UNSW_ATTACK_TO_CLASS.get(label, 0) for label in raw_labels],
                dtype=np.int64,
            )
            labels = mapped

        return features, labels

    def fit_transform(
        self,
        train_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit on training data and transform in a single pass.

        Args:
            train_df: Training DataFrame.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (features, labels)
        """
        self.fit(train_df)
        features, labels = self.transform(train_df, has_labels=True)
        return features, labels

    def save(self, path: str | Path) -> None:
        """Save fitted preprocessor state to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> UNSWDataPreprocessor:
        """Load fitted preprocessor state from disk."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Preprocessor file not found at: {in_path}")
        with open(in_path, "rb") as f:
            return pickle.load(f)
