
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results" / "evaluation_audit"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("SMART TRAFFIC SIGN RECOGNITION")
print("PHASE 5: EVALUATION AUDIT")
print("=" * 55)

# ==========================================
# 2. LOAD ORIGINAL DATASET
# ==========================================

train_df = pd.read_csv(BASE_DIR / "Train.csv")
test_df = pd.read_csv(BASE_DIR / "Test.csv")

print("\nOriginal Training Images:", len(train_df))
print("Original Testing Images:", len(test_df))
print("Number of Classes:", train_df["ClassId"].nunique())

# ==========================================
# 3. RECREATE OUR ORIGINAL SPLIT
# ==========================================

# Same settings used in 02_preprocessing.py

train_data, val_data = train_test_split(
    train_df,
    test_size=0.20,
    random_state=42,
    stratify=train_df["ClassId"]
)

train_data = train_data.copy()
val_data = val_data.copy()

print("\nCurrent Dataset Split:")
print("Training:", len(train_data))
print("Validation:", len(val_data))
print("Testing:", len(test_df))

# ==========================================
# 4. EXTRACT IMAGE GROUPS
# ==========================================

# Example GTSRB filename:
# 00005_00031_00001.png
#
# 00005 = Class ID
# 00031 = Image sequence / track ID
# 00001 = Frame within the sequence

def get_group(row):

    image_path = str(row["Path"]).replace("\\", "/")
    filename = Path(image_path).stem

    parts = filename.split("_")

    if len(parts) < 3:
        raise ValueError(
            f"Unexpected GTSRB filename: {filename}"
        )

    class_id = int(row["ClassId"])
    track_id = parts[1]

    return f"{class_id}_{track_id}"


train_data["Group"] = train_data.apply(
    get_group, axis=1
)

val_data["Group"] = val_data.apply(
    get_group, axis=1
)

# ==========================================
# 5. CHECK GROUP OVERLAP
# ==========================================

train_groups = set(train_data["Group"])
val_groups = set(val_data["Group"])

shared_groups = train_groups.intersection(val_groups)

print("\n" + "=" * 55)
print("GROUP LEAKAGE AUDIT")
print("=" * 55)

print("Training Groups:", len(train_groups))
print("Validation Groups:", len(val_groups))
print("Shared Groups:", len(shared_groups))

train_overlap = train_data[
    train_data["Group"].isin(shared_groups)
]

val_overlap = val_data[
    val_data["Group"].isin(shared_groups)
]

print("\nImages belonging to shared groups:")
print("Training Images:", len(train_overlap))
print("Validation Images:", len(val_overlap))

overlap_percentage = (
    len(val_overlap) / len(val_data) * 100
)

print(
    f"Validation Images in Shared Groups: "
    f"{overlap_percentage:.2f}%"
)

# ==========================================
# 6. CLASS DISTRIBUTION
# ==========================================

print("\n" + "=" * 55)
print("CLASS DISTRIBUTION CHECK")
print("=" * 55)

train_counts = train_data["ClassId"].value_counts()
val_counts = val_data["ClassId"].value_counts()
test_counts = test_df["ClassId"].value_counts()

distribution = pd.DataFrame({
    "Train": train_counts,
    "Validation": val_counts,
    "Test": test_counts
}).fillna(0).astype(int).sort_index()

distribution.index.name = "ClassId"

print(distribution.to_string())

distribution.to_csv(
    RESULT_DIR / "class_distribution.csv"
)

# ==========================================
# 7. SAVE OVERLAPPING GROUP DETAILS
# ==========================================

overlap_rows = []

for group in sorted(shared_groups):

    train_count = int(
        (train_data["Group"] == group).sum()
    )

    val_count = int(
        (val_data["Group"] == group).sum()
    )

    overlap_rows.append({
        "Group": group,
        "Train_Images": train_count,
        "Validation_Images": val_count
    })

overlap_df = pd.DataFrame(
    overlap_rows,
    columns=[
        "Group",
        "Train_Images",
        "Validation_Images"
    ]
)

overlap_df.to_csv(
    RESULT_DIR / "overlapping_groups.csv",
    index=False
)

# ==========================================
# 8. SAVE AUDIT SUMMARY
# ==========================================

summary = f"""
SMART TRAFFIC SIGN RECOGNITION
EVALUATION AUDIT

Training Images: {len(train_data)}
Validation Images: {len(val_data)}
Testing Images: {len(test_df)}

Training Groups: {len(train_groups)}
Validation Groups: {len(val_groups)}
Shared Groups: {len(shared_groups)}

Training Images in Shared Groups: {len(train_overlap)}
Validation Images in Shared Groups: {len(val_overlap)}

Validation Group Overlap: {overlap_percentage:.2f}%
"""

with open(
    RESULT_DIR / "audit_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

# ==========================================
# 9. FINAL AUDIT RESULT
# ==========================================

print("\n" + "=" * 55)
print("FINAL AUDIT RESULT")
print("=" * 55)

if len(shared_groups) > 0:

    print("SHARED GROUPS DETECTED!")

    print(
        "Training and Validation contain "
        "images from the same GTSRB sequences."
    )

    print(
        "A group-aware validation split "
        "is recommended."
    )

else:

    print("NO SHARED GROUPS DETECTED.")

    print(
        "The reconstructed split is "
        "separated by image sequence."
    )

print("\nAudit reports saved to:")
print(RESULT_DIR)

print("\nEVALUATION AUDIT COMPLETED!")
