
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

# ==========================================
# 1. SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "group_aware_data"

OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (30, 30)
NUM_CLASSES = 43
RANDOM_STATE = 42

print("=" * 55)
print("SMART TRAFFIC SIGN RECOGNITION")
print("GROUP-AWARE DATA SPLITTING")
print("=" * 55)

# ==========================================
# 2. LOAD CSV FILES
# ==========================================

train_df = pd.read_csv(BASE_DIR / "Train.csv")
test_df = pd.read_csv(BASE_DIR / "Test.csv")

print("\nOriginal Training:", len(train_df))
print("Original Testing:", len(test_df))

# ==========================================
# 3. IDENTIFY IMAGE GROUPS
# ==========================================

def get_group(row):
    filename = Path(
        str(row["Path"]).replace("\\", "/")
    ).stem

    parts = filename.split("_")

    if len(parts) != 3:
        raise ValueError(
            f"Invalid image filename: {filename}"
        )

    class_id = int(row["ClassId"])
    track_id = parts[1]

    return f"{class_id}_{track_id}"


train_df["Group"] = train_df.apply(
    get_group, axis=1
)

# ==========================================
# 4. GROUP-AWARE SPLITTING
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

candidates = []

for train_idx, val_idx in splitter.split(
    train_df,
    train_df["ClassId"],
    groups=train_df["Group"]
):
    train_part = train_df.iloc[train_idx]
    val_part = train_df.iloc[val_idx]

    # Require all 43 classes in both sets
    if (
        train_part["ClassId"].nunique() != NUM_CLASSES
        or val_part["ClassId"].nunique() != NUM_CLASSES
    ):
        continue

    # Prefer validation size close to 20%
    size_error = abs(
        len(val_part) / len(train_df) - 0.20
    )

    train_dist = (
        train_part["ClassId"]
        .value_counts(normalize=True)
        .reindex(range(NUM_CLASSES), fill_value=0)
    )

    val_dist = (
        val_part["ClassId"]
        .value_counts(normalize=True)
        .reindex(range(NUM_CLASSES), fill_value=0)
    )

    distribution_error = (
        abs(train_dist - val_dist).sum() / 2
    )

    score = size_error + distribution_error

    candidates.append(
        (score, train_idx, val_idx)
    )

if not candidates:
    raise ValueError(
        "No suitable group-aware split found."
    )

_, train_idx, val_idx = min(
    candidates,
    key=lambda item: item[0]
)

train_data = train_df.iloc[train_idx].copy()
val_data = train_df.iloc[val_idx].copy()

# ==========================================
# 5. VERIFY NO GROUP LEAKAGE
# ==========================================

train_groups = set(train_data["Group"])
val_groups = set(val_data["Group"])

shared_groups = train_groups & val_groups

print("\nNEW DATA SPLIT")
print("Training:", len(train_data))
print("Validation:", len(val_data))
print("Testing:", len(test_df))

print("\nGROUP AUDIT")
print("Training Groups:", len(train_groups))
print("Validation Groups:", len(val_groups))
print("Shared Groups:", len(shared_groups))

assert len(shared_groups) == 0, (
    "Group leakage detected!"
)

assert (
    len(train_data) + len(val_data)
    == len(train_df)
)

assert train_data["ClassId"].nunique() == 43
assert val_data["ClassId"].nunique() == 43

print("\nNO GROUP LEAKAGE DETECTED!")

# ==========================================
# 6. SAVE SPLIT INFORMATION
# ==========================================

train_data.to_csv(
    OUTPUT_DIR / "train_split.csv",
    index=False
)

val_data.to_csv(
    OUTPUT_DIR / "val_split.csv",
    index=False
)

# ==========================================
# 7. RESOLVE IMAGE PATHS
# ==========================================

def find_image_path(row, subset):

    original = str(row["Path"]).replace("\\", "/")
    filename = Path(original).name
    class_id = int(row["ClassId"])

    candidates = [
        BASE_DIR / original,
        BASE_DIR / subset / str(class_id) / filename,
        BASE_DIR / subset / f"{class_id:05d}" / filename,
        BASE_DIR / subset / filename
    ]

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Image not found: {original}"
    )

# ==========================================
# 8. PREPROCESS AND SAVE IMAGES
# ==========================================

def process_dataset(dataframe, name, subset):

    print(f"\nProcessing {name} images...")

    # Memory-mapped output avoids loading
    # all processed images into RAM.
    X = np.lib.format.open_memmap(
        OUTPUT_DIR / f"X_{name}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(dataframe), 30, 30, 3)
    )

    y = dataframe["ClassId"].to_numpy(
        dtype=np.int64
    )

    for i, (_, row) in enumerate(
        dataframe.iterrows()
    ):
        path = find_image_path(row, subset)

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = image.resize(
                IMG_SIZE,
                Image.Resampling.BICUBIC
            )

            X[i] = (
                np.asarray(image, dtype=np.float32)
                / 255.0
            )

        if (i + 1) % 5000 == 0:
            print(
                f"{name}: {i + 1}/{len(dataframe)}"
            )

    X.flush()
    del X

    np.save(
        OUTPUT_DIR / f"y_{name}.npy",
        y
    )

    print(f"{name} saved successfully!")

# ==========================================
# 9. CREATE NEW PROCESSED DATA
# ==========================================

process_dataset(
    train_data, "train", "Train"
)

process_dataset(
    val_data, "val", "Train"
)

process_dataset(
    test_df, "test", "Test"
)

# ==========================================
# 10. FINAL VERIFICATION
# ==========================================

print("\n" + "=" * 55)
print("FINAL VERIFICATION")
print("=" * 55)

for name in ["train", "val", "test"]:
    X = np.load(
        OUTPUT_DIR / f"X_{name}.npy",
        mmap_mode="r"
    )

    y = np.load(
        OUTPUT_DIR / f"y_{name}.npy"
    )

    print(
        f"{name}: {X.shape}, "
        f"Labels: {y.shape}"
    )

    del X

print("\nShared Groups:", len(shared_groups))
print("All 43 classes preserved.")
print("Original files were not modified.")

print("\nGROUP-AWARE PREPROCESSING COMPLETED!")
