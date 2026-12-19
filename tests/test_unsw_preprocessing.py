"""Unit tests for UNSW-NB15 preprocessing module."""

import numpy as np
import pandas as pd
import pytest

from src.data.unsw_config import (
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
    UNSW_CLASS_NAMES,
    UNSW_COLUMNS,
    UNSW_NUM_CLASSES,
)
from src.data.unsw_preprocessing import UNSWDataPreprocessor


@pytest.fixture
def dummy_unsw_df():
    """Create a synthetic DataFrame matching UNSW-NB15 schema."""
    n = 20
    data = {}
    data["id"] = list(range(1, n + 1))
    for col in NUMERICAL_COLUMNS:
        data[col] = np.random.uniform(0, 100, size=n).astype(np.float32)

    data["proto"] = np.random.choice(["tcp", "udp", "arp"], size=n)
    data["service"] = np.random.choice(["http", "ftp", "dns", "-"], size=n)
    data["state"] = np.random.choice(["FIN", "CON", "INT"], size=n)

    # All 10 classes
    classes = list(UNSW_CLASS_NAMES.values())
    data[TARGET_COLUMN] = np.random.choice(classes, size=n)
    data["label"] = [0 if c == "Normal" else 1 for c in data[TARGET_COLUMN]]

    return pd.DataFrame(data)


def test_unsw_preprocessor_fit_transform(dummy_unsw_df):
    """Test fitting and transforming UNSW-NB15 data."""
    prep = UNSWDataPreprocessor()
    features, labels = prep.fit_transform(dummy_unsw_df)

    assert prep.is_fitted is True
    assert features.shape[0] == len(dummy_unsw_df)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()

    assert labels.shape[0] == len(dummy_unsw_df)
    assert labels.dtype == np.int64
    assert (labels >= 0).all() and (labels < UNSW_NUM_CLASSES).all()


def test_unsw_preprocessor_no_data_leakage(dummy_unsw_df):
    """Verify test data with unseen categories does not cause crash or dimension mismatch."""
    prep = UNSWDataPreprocessor()
    prep.fit(dummy_unsw_df)

    # Test DataFrame with unseen protocol and state
    test_df = dummy_unsw_df.copy()
    test_df.loc[0, "proto"] = "rare_protocol_xyz"
    test_df.loc[0, "state"] = "unknown_state_abc"

    features, labels = prep.transform(test_df)
    assert features.shape[1] == prep.feature_dimension
    assert np.isfinite(features).all()


def test_unsw_preprocessor_save_load(dummy_unsw_df, tmp_path):
    """Test saving and loading preprocessor state."""
    prep = UNSWDataPreprocessor()
    prep.fit(dummy_unsw_df)

    save_path = tmp_path / "unsw_preprocessor.pkl"
    prep.save(save_path)
    assert save_path.exists()

    loaded_prep = UNSWDataPreprocessor.load(save_path)
    assert loaded_prep.is_fitted is True
    assert loaded_prep.feature_dimension == prep.feature_dimension

    f1, _ = prep.transform(dummy_unsw_df)
    f2, _ = loaded_prep.transform(dummy_unsw_df)
    np.testing.assert_allclose(f1, f2)
