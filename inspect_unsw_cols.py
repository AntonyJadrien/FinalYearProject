import pandas as pd
from pathlib import Path

train_path = Path("data/raw/unsw_nb15/UNSW_NB15_training-set.csv")
test_path = Path("data/raw/unsw_nb15/UNSW_NB15_testing-set.csv")

train_df = pd.read_csv(train_path, nrows=5000)

print("Column data types:")
for col in train_df.columns:
    dtype = train_df[col].dtype
    if dtype == 'object':
        n_unique = train_df[col].nunique()
        print(f"  {col}: {dtype} (unique: {n_unique}) -> {train_df[col].unique()[:5]}")
    else:
        print(f"  {col}: {dtype}")

# Check all object columns in full dataset
train_full = pd.read_csv(train_path)
test_full = pd.read_csv(test_path)

object_cols = [c for c in train_full.columns if train_full[c].dtype == 'object']
print(f"\nObject columns in train: {object_cols}")

for c in ['proto', 'service', 'state', 'attack_cat']:
    train_vals = set(train_full[c].dropna().astype(str).str.strip().unique())
    test_vals = set(test_full[c].dropna().astype(str).str.strip().unique())
    diff = test_vals - train_vals
    print(f"\nColumn '{c}':")
    print(f"  Train unique: {len(train_vals)}, Test unique: {len(test_vals)}")
    if diff:
        print(f"  Unseen in train: {len(diff)} values: {list(diff)[:10]}")

print("\nExact unique attack_cat values in train:")
print(sorted(list(train_full['attack_cat'].astype(str).str.strip().unique())))
print("\nExact unique attack_cat values in test:")
print(sorted(list(test_full['attack_cat'].astype(str).str.strip().unique())))
