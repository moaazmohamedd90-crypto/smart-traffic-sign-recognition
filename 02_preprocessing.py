
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (30, 30)

train_df = pd.read_csv(BASE_DIR / "Train.csv")
test_df = pd.read_csv(BASE_DIR / "Test.csv")

print("=" * 50)
print("SMART TRAFFIC SIGN RECOGNITION")
print("DATA PREPROCESSING")
print("=" * 50)

print("Original Training Images:", len(train_df))
print("Original Testing Images:", len(test_df))

# ==========================================
# 2. FIX IMAGE PATHS
# ==========================================

def find_image_path(row):

    original_path = str(row["Path"]).replace("\\", "/")
    path = BASE_DIR / original_path

    # Case 1: Original CSV path
    if path.is_file():
        return str(path)

    filename = Path(original_path).name
    class_id = int(row["ClassId"])

    # Case 2: Zero-padded folder (00005)
    path = BASE_DIR / "Train" / f"{class_id:05d}" / filename

    if path.is_file():
        return str(path)

    # Case 3: Normal folder (5)
    path = BASE_DIR / "Train" / str(class_id) / filename

    if path.is_file():
        return str(path)

    # Case 4: Test images
    path = BASE_DIR / "Test" / filename

    if path.is_file():
        return str(path)

    return None


print("\nChecking image paths...")

train_df["FullPath"] = train_df.apply(
    find_image_path, axis=1
)

test_df["FullPath"] = test_df.apply(
    find_image_path, axis=1
)

missing_train = train_df["FullPath"].isna().sum()
missing_test = test_df["FullPath"].isna().sum()

print("Missing Training Images:", missing_train)
print("Missing Testing Images:", missing_test)

if missing_train > 0 or missing_test > 0:
    print("\nExamples of missing files:")
    print(train_df.loc[
        train_df["FullPath"].isna(), "Path"
    ].head())

    print(test_df.loc[
        test_df["FullPath"].isna(), "Path"
    ].head())

    raise FileNotFoundError(
        "Some dataset images were not found. "
        "Check the Train and Test folders."
    )

print("All image paths verified successfully!")

# ==========================================
# 3. TRAIN / VALIDATION SPLIT
# ==========================================

train_data, val_data = train_test_split(
    train_df,
    test_size=0.20,
    random_state=42,
    stratify=train_df["ClassId"]
)

print("\nAfter Splitting:")
print("Training:", len(train_data))
print("Validation:", len(val_data))
print("Testing:", len(test_df))

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def load_images(dataframe, name):

    images = np.empty(
        (len(dataframe), 30, 30, 3),
        dtype=np.float32
    )

    labels = np.empty(
        len(dataframe),
        dtype=np.int64
    )

    for i, (_, row) in enumerate(dataframe.iterrows()):

        image_path = row["FullPath"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(IMG_SIZE)

            images[i] = (
                np.asarray(image, dtype=np.float32) / 255.0
            )

        labels[i] = int(row["ClassId"])

        if (i + 1) % 5000 == 0:
            print(
                f"{name}: {i + 1}/{len(dataframe)} images"
            )

    return images, labels


print("\nLoading training images...")
X_train, y_train = load_images(
    train_data, "Training"
)

print("\nLoading validation images...")
X_val, y_val = load_images(
    val_data, "Validation"
)

print("\nLoading testing images...")
X_test, y_test = load_images(
    test_df, "Testing"
)

# ==========================================
# 5. CHECK DATA SHAPES
# ==========================================

print("\n" + "=" * 50)
print("DATA SHAPES")
print("=" * 50)

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("\nPixel Range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())

print("\nNumber of Classes:", len(np.unique(y_train)))

# ==========================================
# 6. SAVE PROCESSED DATA
# ==========================================

output_dir = BASE_DIR / "processed_data"
output_dir.mkdir(exist_ok=True)

np.save(output_dir / "X_train.npy", X_train)
np.save(output_dir / "y_train.npy", y_train)

np.save(output_dir / "X_val.npy", X_val)
np.save(output_dir / "y_val.npy", y_val)

np.save(output_dir / "X_test.npy", X_test)
np.save(output_dir / "y_test.npy", y_test)

print("\nProcessed data saved successfully!")

# ==========================================
# 7. DISPLAY SAMPLE IMAGES
# ==========================================

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i])
    ax.set_title(f"Class: {y_train[i]}")
    ax.axis("off")

plt.suptitle("Preprocessed Traffic Sign Images")
plt.tight_layout()
plt.show()

print("\nPREPROCESSING COMPLETED!")
