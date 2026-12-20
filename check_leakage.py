
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "group_aware_data"

train = pd.read_csv(DATA_DIR / "train_split.csv")
val = pd.read_csv(DATA_DIR / "val_split.csv")

y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

train_groups = set(train["Group"].astype(str))
val_groups = set(val["Group"].astype(str))

shared_groups = train_groups & val_groups

train_paths = set(train["Path"].astype(str))
val_paths = set(val["Path"].astype(str))

shared_paths = train_paths & val_paths

print("=" * 55)
print("GROUP-AWARE DATA LEAKAGE VERIFICATION")
print("=" * 55)

print("Training Images:", len(train))
print("Validation Images:", len(val))

print("Training Groups:", len(train_groups))
print("Validation Groups:", len(val_groups))

print("Shared Groups:", len(shared_groups))
print("Shared Image Paths:", len(shared_paths))

assert len(shared_groups) == 0
assert len(shared_paths) == 0

assert len(train) == len(y_train)
assert len(val) == len(y_val)

assert np.array_equal(
    train["ClassId"].to_numpy(),
    y_train
)

assert np.array_equal(
    val["ClassId"].to_numpy(),
    y_val
)

print("\nPASS: No Shared Groups!")
print("PASS: No Shared Image Paths!")
print("PASS: Labels Match Saved Data!")
print("\nGROUP-AWARE SPLIT VERIFIED!")
