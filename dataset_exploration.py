
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Dataset location
BASE_DIR = Path(__file__).resolve().parent

train_df = pd.read_csv(BASE_DIR / "Train.csv")
test_df = pd.read_csv(BASE_DIR / "Test.csv")

# Dataset information
print("Training Images:", len(train_df))
print("Testing Images:", len(test_df))
print("Number of Classes:", train_df["ClassId"].nunique())

# Class distribution
class_counts = train_df["ClassId"].value_counts().sort_index()

plt.figure(figsize=(12, 5))
class_counts.plot(kind="bar")
plt.title("Traffic Sign Class Distribution")
plt.xlabel("Class ID")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.show()

# Display sample images
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for ax, (_, row) in zip(axes.flat, train_df.head(10).iterrows()):
    image_path = BASE_DIR / row["Path"]

    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(f"Class {row['ClassId']}")
    ax.axis("off")

plt.tight_layout()
plt.show()
