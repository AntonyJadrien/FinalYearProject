import pandas as pd
from pathlib import Path

train_path = Path("data/raw/unsw_nb15/UNSW_NB15_training-set.csv")
test_path = Path("data/raw/unsw_nb15/UNSW_NB15_testing-set.csv")
feat_path = Path("data/raw/unsw_nb15/NUSW-NB15_features.csv")

print("Loading samples...")
train_df = pd.read_csv(train_path, nrows=10)
test_df = pd.read_csv(test_path, nrows=10)

print(f"Train columns count: {len(train_df.columns)}")
print("Train columns:", list(train_df.columns))
print(f"\nTest columns count: {len(test_df.columns)}")
print("Test columns:", list(test_df.columns))

# Full counts and class distribution
print("\nReading full training data for shape and label distribution...")
train_full = pd.read_csv(train_path)
test_full = pd.read_csv(test_path)

print(f"Train shape: {train_full.shape}")
print(f"Test shape: {test_full.shape}")

if 'attack_cat' in train_full.columns:
    print("\nTrain attack_cat counts (raw):")
    print(train_full['attack_cat'].value_counts(dropna=False))
    print("\nTest attack_cat counts (raw):")
    print(test_full['attack_cat'].value_counts(dropna=False))

if 'label' in train_full.columns:
    print("\nTrain binary label counts:")
    print(train_full['label'].value_counts(dropna=False))
    print("\nTest binary label counts:")
    print(test_full['label'].value_counts(dropna=False))

print("\nNull values in train:")
print(train_full.isnull().sum()[train_full.isnull().sum() > 0])
print("\nNull values in test:")
print(test_full.isnull().sum()[test_full.isnull().sum() > 0])

# Inspect features.csv
if feat_path.exists():
    try:
        feat_df = pd.read_csv(feat_path, encoding='cp1252')
        print(f"\nFeatures metadata shape: {feat_df.shape}")
        print(feat_df.head(10))
    except Exception as e:
        print(f"Error reading features.csv: {e}")
