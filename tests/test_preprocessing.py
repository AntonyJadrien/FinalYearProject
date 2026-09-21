"""Unit tests for NSL-KDD loading, quality reporting, label mapping, and preprocessing."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.config import (
    ATTACK_TO_CLASS,
    CLASS_NAMES,
    NSL_KDD_COLUMNS,
    DataConfig,
)
from src.data.preprocessing import (
    NSLDataPreprocessor,
    generate_data_quality_report,
    load_nsl_kdd,
    map_attack_labels,
    save_as_csv,
)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Generate a small synthetic raw DataFrame conforming to NSL-KDD 43-column schema."""
    rows = []
    # Normal sample
    rows.append([0, "tcp", "http", "SF", 181, 5450, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 9, 9, 1.0, 0.0, 0.11, 0.0, 0.0, 0.0, 0.0, 0.0, "normal", 21])
    # DoS sample (neptune)
    rows.append([0, "tcp", "private", "S0", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 120, 10, 1.0, 1.0, 0.0, 0.0, 0.08, 0.06, 0.0, 255, 10, 0.04, 0.06, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, "neptune", 18])
    # Probe sample (satan)
    rows.append([0, "tcp", "private", "REJ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 250, 5, 0.0, 0.0, 1.0, 1.0, 0.02, 0.07, 0.0, 255, 5, 0.02, 0.07, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, "satan", 20])
    # R2L sample (guess_passwd)
    rows.append([0, "tcp", "telnet", "SF", 120, 180, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 10, 5, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, "guess_passwd", 12])
    # U2R sample (buffer_overflow)
    rows.append([12, "tcp", "telnet", "SF", 300, 1200, 0, 0, 0, 2, 0, 1, 1, 1, 0, 2, 1, 0, 0, 0, 0, 0, 1, 1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1, 1, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, "buffer_overflow", 8])

    df = pd.DataFrame(rows, columns=NSL_KDD_COLUMNS)
    return df


def test_load_nsl_kdd_with_synthetic_file(tmp_path: Path, sample_raw_df: pd.DataFrame):
    """Verify loading from a generated TXT file matches expected schema."""
    file_path = tmp_path / "synthetic_kdd.txt"
    sample_raw_df.to_csv(file_path, header=False, index=False)

    df = load_nsl_kdd(file_path)
    assert df.shape == (5, 43)
    assert list(df.columns) == NSL_KDD_COLUMNS
    assert df["protocol_type"].iloc[0] == "tcp"
    assert df["label"].iloc[0] == "normal"


def test_load_nsl_kdd_nonexistent_file():
    """Verify FileNotFoundError on missing path."""
    with pytest.raises(FileNotFoundError, match="not found"):
        load_nsl_kdd("non_existent_file.txt")


def test_load_nsl_kdd_empty_file(tmp_path: Path):
    """Verify ValueError on empty file."""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_nsl_kdd(empty_file)


def test_load_nsl_kdd_schema_mismatch(tmp_path: Path):
    """Verify ValueError when file has wrong number of columns."""
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("1,2,3,4\n5,6,7,8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Schema mismatch"):
        load_nsl_kdd(bad_file, expected_num_columns=43)


def test_load_nsl_kdd_real_raw_files():
    """Verify loading real KDDTrain+ and KDDTest+ files if present in data/raw."""
    train_path = Path("data/raw/KDDTrain+.txt")
    test_path = Path("data/raw/KDDTest+.txt")

    if train_path.exists():
        df_train = load_nsl_kdd(train_path)
        assert len(df_train) == 125973
        assert df_train.shape[1] == 43

    if test_path.exists():
        df_test = load_nsl_kdd(test_path)
        assert len(df_test) == 22544
        assert df_test.shape[1] == 43


def test_data_quality_report(sample_raw_df: pd.DataFrame):
    """Verify data quality report structure and accuracy."""
    report = generate_data_quality_report(sample_raw_df)

    assert report["num_rows"] == 5
    assert report["num_columns"] == 43
    assert report["total_missing_values"] == 0
    assert report["duplicate_rows"] == 0
    assert len(report["unknown_labels"]) == 0
    assert report["five_class_distribution"]["Normal"] == 1
    assert report["five_class_distribution"]["DoS"] == 1
    assert report["five_class_distribution"]["Probe"] == 1
    assert report["five_class_distribution"]["R2L"] == 1
    assert report["five_class_distribution"]["U2R"] == 1


def test_map_attack_labels_all_classes():
    """Verify mapping of all five classes to integers 0..4."""
    labels = ["normal", "neptune", "satan", "guess_passwd", "buffer_overflow"]
    mapped = map_attack_labels(labels)
    np.testing.assert_array_equal(mapped, np.array([0, 1, 2, 3, 4], dtype=np.int64))


def test_map_attack_labels_unknown_detection():
    """Verify unknown labels raise informative ValueError."""
    labels = ["normal", "unknown_attack_xyz"]
    with pytest.raises(ValueError, match="unknown attack labels"):
        map_attack_labels(labels)


def test_preprocessor_onehot_fit_transform(sample_raw_df: pd.DataFrame):
    """Verify one-hot encoding produces correct feature dimensions and mapped labels."""
    preprocessor = NSLDataPreprocessor(categorical_encoding="onehot", scaler_type="standard")
    features, labels = preprocessor.fit_transform(sample_raw_df)

    # 3 categoricals (protocol, service, flag) one-hot encoded + 38 numerical features
    # For sample_raw_df: protocol=1 ('tcp'), service=3 ('http', 'private', 'telnet'), flag=3 ('SF', 'S0', 'REJ') -> 7 one-hot + 38 = 45
    assert features.ndim == 2
    assert features.shape[0] == len(sample_raw_df)
    assert features.shape[1] == preprocessor.feature_dim
    assert labels.shape == (len(sample_raw_df),)
    assert np.all((labels >= 0) & (labels <= 4))
    assert preprocessor.is_fitted is True


def test_preprocessor_ordinal_fit_transform(sample_raw_df: pd.DataFrame):
    """Verify ordinal encoding produces exactly 41 features."""
    preprocessor = NSLDataPreprocessor(categorical_encoding="ordinal", scaler_type="standard")
    features, labels = preprocessor.fit_transform(sample_raw_df)

    # 3 ordinal categorical + 38 numerical = 41 features
    assert features.shape == (len(sample_raw_df), 41)
    assert preprocessor.feature_dim == 41


def test_preprocessor_prevents_leakage(sample_raw_df: pd.DataFrame):
    """Verify test data transform does not alter training statistics."""
    train_df = sample_raw_df.iloc[:3].copy()
    test_df = sample_raw_df.iloc[3:].copy()

    preprocessor = NSLDataPreprocessor()
    preprocessor.fit(train_df)

    train_mean = preprocessor.num_scaler.mean_.copy()
    _ = preprocessor.transform(test_df)

    # Scaler mean must not have changed after transforming test data
    np.testing.assert_array_almost_equal(preprocessor.num_scaler.mean_, train_mean)


def test_preprocessor_unfitted_raises():
    """Verify transform() before fit() raises RuntimeError."""
    preprocessor = NSLDataPreprocessor()
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(RuntimeError, match="fit"):
        preprocessor.transform(df)


def test_save_as_csv(tmp_path: Path, sample_raw_df: pd.DataFrame):
    """Verify saving DataFrame to CSV creates directories and valid file."""
    out_file = tmp_path / "sub" / "saved.csv"
    saved_path = save_as_csv(sample_raw_df, out_file)

    assert saved_path.exists()
    loaded = pd.read_csv(saved_path)
    assert len(loaded) == len(sample_raw_df)
