
# ============================================================
# SMART TRAFFIC SIGN RECOGNITION
# AI303 - NEURAL NETWORKS PROJECT
#
# MODEL: DF-CNN GROUP-AWARE BASELINE
#
# Features:
# 1. Group-Aware Dataset
# 2. Data Leakage Verification
# 3. Data Augmentation
# 4. DF-CNN Architecture
# 5. Model Training
# 6. Early Stopping
# 7. Learning Rate Scheduler
# 8. Model Evaluation
# 9. Classification Report
# 10. Confusion Matrix
# 11. Training Graphs
# 12. Saving Models and Results
#
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "group_aware_data"

MODEL_DIR = BASE_DIR / "models"

RESULT_DIR = (
    BASE_DIR / "results" / "df_cnn_group_aware"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    MODEL_DIR / "df_cnn_group_aware.keras"
)

NUM_CLASSES = 43

IMAGE_HEIGHT = 30
IMAGE_WIDTH = 30
IMAGE_CHANNELS = 3

IMAGE_SHAPE = (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGE_CHANNELS
)

BATCH_SIZE = 32
EPOCHS = 50

LEARNING_RATE = 0.0003

RANDOM_SEED = 42

tf.keras.utils.set_random_seed(
    RANDOM_SEED
)

print("\n" + "=" * 65)
print("SMART TRAFFIC SIGN RECOGNITION")
print("AI303 - NEURAL NETWORKS")
print("MODEL: DF-CNN GROUP-AWARE")
print("=" * 65)


# ============================================================
# 3. VERIFY REQUIRED FILES
# ============================================================

print("\nChecking Dataset Files...")

required_files = [
    "X_train.npy",
    "y_train.npy",
    "X_val.npy",
    "y_val.npy",
    "X_test.npy",
    "y_test.npy",
    "train_split.csv",
    "val_split.csv"
]

for filename in required_files:

    file_path = DATA_DIR / filename

    if not file_path.exists():

        raise FileNotFoundError(
            f"\nMissing File: {file_path}\n"
            "Please run 06_group_aware_split.py first."
        )

print("All Required Files Found!")


# ============================================================
# 4. LOAD PROCESSED DATASET
# ============================================================

print("\nLoading Group-Aware Dataset...")

X_train = np.load(
    DATA_DIR / "X_train.npy"
)

y_train = np.load(
    DATA_DIR / "y_train.npy"
)

X_val = np.load(
    DATA_DIR / "X_val.npy"
)

y_val = np.load(
    DATA_DIR / "y_val.npy"
)

X_test = np.load(
    DATA_DIR / "X_test.npy"
)

y_test = np.load(
    DATA_DIR / "y_test.npy"
)

print("\nDataset Shapes:")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ============================================================
# 5. DATASET VALIDATION
# ============================================================

print("\nValidating Dataset...")

assert X_train.shape[1:] == IMAGE_SHAPE
assert X_val.shape[1:] == IMAGE_SHAPE
assert X_test.shape[1:] == IMAGE_SHAPE

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)

assert len(np.unique(y_train)) == NUM_CLASSES
assert len(np.unique(y_val)) == NUM_CLASSES
assert len(np.unique(y_test)) == NUM_CLASSES

for labels in [y_train, y_val, y_test]:

    assert labels.min() >= 0
    assert labels.max() < NUM_CLASSES

print("Dataset Validation Successful!")

print("\nImage Pixel Range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())


# ============================================================
# 6. VERIFY NO GROUP LEAKAGE
# ============================================================

print("\n" + "=" * 65)
print("GROUP-AWARE DATA LEAKAGE CHECK")
print("=" * 65)

train_df = pd.read_csv(
    DATA_DIR / "train_split.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "val_split.csv"
)

train_groups = set(
    train_df["Group"].astype(str)
)

val_groups = set(
    val_df["Group"].astype(str)
)

shared_groups = (
    train_groups.intersection(val_groups)
)

print("Training Groups:", len(train_groups))

print("Validation Groups:", len(val_groups))

print("Shared Groups:", len(shared_groups))

assert len(shared_groups) == 0, (
    "Group Leakage Detected!"
)

assert len(train_df) == len(X_train)
assert len(val_df) == len(X_val)

# Verify CSV labels match array labels
assert np.array_equal(
    train_df["ClassId"].to_numpy(),
    y_train
), "Training labels do not match CSV."

assert np.array_equal(
    val_df["ClassId"].to_numpy(),
    y_val
), "Validation labels do not match CSV."

print("\nNO GROUP LEAKAGE DETECTED!")
print("Training and Validation Groups Are Separate.")


# ============================================================
# 7. DATA AUGMENTATION
# ============================================================

print("\n" + "=" * 65)
print("DATA AUGMENTATION")
print("=" * 65)

# Augmentation settings inspired by the research paper:
#
# Rotation: +/- 10 degrees
# Zoom: 15%
# Width Shift: 10%
# Height Shift: 10%
# Shear: implementation uses 15 degrees
#
# No horizontal or vertical flipping:
# Flipping a traffic sign can change its meaning.

train_datagen = ImageDataGenerator(

    rotation_range=10,

    zoom_range=0.15,

    width_shift_range=0.10,

    height_shift_range=0.10,

    shear_range=15,

    horizontal_flip=False,

    vertical_flip=False,

    fill_mode="nearest"
)

train_generator = train_datagen.flow(

    X_train,

    y_train,

    batch_size=BATCH_SIZE,

    shuffle=True,

    seed=RANDOM_SEED
)

print("Rotation Range: +/- 10 degrees")
print("Zoom Range: 15%")
print("Width Shift: 10%")
print("Height Shift: 10%")
print("Shear Range: 15 degrees")
print("Horizontal Flip: Disabled")
print("Vertical Flip: Disabled")

print("\nData Augmentation Ready!")


# ============================================================
# 8. BUILD DF-CNN ARCHITECTURE
# ============================================================

print("\n" + "=" * 65)
print("BUILDING DF-CNN ARCHITECTURE")
print("=" * 65)

# Paper-inspired architecture:
# Input -> Conv32 -> Pool
#       -> Conv64 -> Pool
#       -> Conv128 -> Pool
#       -> Flatten
#       -> Dense128
#       -> Dropout0.5
#       -> Softmax43
#
# This is a reproduction choice, not a claim
# that every undocumented paper detail is identical.

model = models.Sequential(

    [

        # ------------------------------------------
        # INPUT LAYER
        # ------------------------------------------

        layers.Input(
            shape=IMAGE_SHAPE
        ),

        # ------------------------------------------
        # CONVOLUTION BLOCK 1
        # ------------------------------------------

        layers.Conv2D(

            filters=32,

            kernel_size=(3, 3),

            activation="relu",

            padding="valid",

            name="conv_block_1"

        ),

        layers.MaxPooling2D(

            pool_size=(2, 2),

            name="pool_block_1"

        ),

        # ------------------------------------------
        # CONVOLUTION BLOCK 2
        # ------------------------------------------

        layers.Conv2D(

            filters=64,

            kernel_size=(3, 3),

            activation="relu",

            padding="valid",

            name="conv_block_2"

        ),

        layers.MaxPooling2D(

            pool_size=(2, 2),

            name="pool_block_2"

        ),

        # ------------------------------------------
        # CONVOLUTION BLOCK 3
        # ------------------------------------------

        layers.Conv2D(

            filters=128,

            kernel_size=(3, 3),

            activation="relu",

            padding="valid",

            name="conv_block_3"

        ),

        layers.MaxPooling2D(

            pool_size=(2, 2),

            name="pool_block_3"

        ),

        # ------------------------------------------
        # FEATURE REPRESENTATION
        # ------------------------------------------

        layers.Flatten(
            name="flatten_features"
        ),

        # ------------------------------------------
        # FULLY CONNECTED LAYER
        # ------------------------------------------

        layers.Dense(

            units=128,

            activation="relu",

            name="dense_128"

        ),

        # ------------------------------------------
        # DROPOUT
        # ------------------------------------------

        layers.Dropout(

            rate=0.5,

            name="dropout_50"

        ),

        # ------------------------------------------
        # OUTPUT CLASSIFICATION
        # ------------------------------------------

        layers.Dense(

            units=NUM_CLASSES,

            activation="softmax",

            name="output_softmax"

        )

    ],

    name="DF_CNN_Group_Aware"

)


# ============================================================
# 9. COMPILE MODEL
# ============================================================

optimizer = tf.keras.optimizers.Adam(

    learning_rate=LEARNING_RATE

)

model.compile(

    optimizer=optimizer,

    # Labels are integer ClassIds, not one-hot.
    loss="sparse_categorical_crossentropy",

    metrics=[

        "accuracy",

        tf.keras.metrics.SparseTopKCategoricalAccuracy(

            k=3,

            name="top3_accuracy"

        )

    ]

)

print("\nMODEL SUMMARY:")

model.summary()

print("\nTotal Parameters:", model.count_params())


# ============================================================
# 10. TRAINING CALLBACKS
# ============================================================

print("\nPreparing Training Callbacks...")

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(MODEL_PATH),

    monitor="val_accuracy",

    mode="max",

    save_best_only=True,

    verbose=1

)

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    mode="max",

    patience=8,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=3,

    min_lr=0.000001,

    verbose=1

)

callbacks = [

    checkpoint,

    early_stopping,

    reduce_lr

]

print("Callbacks Ready!")


# ============================================================
# 11. MODEL TRAINING
# ============================================================

print("\n" + "=" * 65)
print("STARTING DF-CNN GROUP-AWARE TRAINING")
print("=" * 65)

start_time = time.time()

history = model.fit(

    train_generator,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    callbacks=callbacks,

    verbose=1

)

training_time = time.time() - start_time

print("\nTraining Finished Successfully!")

print(
    f"Training Time: {training_time:.2f} seconds"
)


# ============================================================
# 12. GET BEST EPOCH
# ============================================================

history_dict = history.history

best_epoch = int(

    np.argmax(
        history_dict["val_accuracy"]
    ) + 1

)

best_val_accuracy = float(

    max(
        history_dict["val_accuracy"]
    )

)

print("\nBEST TRAINING RESULTS")

print("Best Epoch:", best_epoch)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)


# ============================================================
# 13. LOAD BEST SAVED MODEL
# ============================================================

print("\nLoading Best Saved Model...")

model = tf.keras.models.load_model(

    str(MODEL_PATH)

)

print("Best Model Loaded Successfully!")


# ============================================================
# 14. VALIDATION EVALUATION
# ============================================================

print("\nEvaluating Validation Dataset...")

val_results = model.evaluate(

    X_val,

    y_val,

    batch_size=BATCH_SIZE,

    verbose=0,

    return_dict=True

)

validation_accuracy = float(
    val_results["accuracy"]
)

validation_loss = float(
    val_results["loss"]
)

print(
    f"Validation Accuracy: "
    f"{validation_accuracy * 100:.2f}%"
)

print(
    f"Validation Loss: "
    f"{validation_loss:.4f}"
)


# ============================================================
# 15. FINAL TEST EVALUATION
# ============================================================

# Do not use test metrics to tune the model.
# Test results are for final reporting.

print("\n" + "=" * 65)
print("FINAL TEST EVALUATION")
print("=" * 65)

test_results = model.evaluate(

    X_test,

    y_test,

    batch_size=BATCH_SIZE,

    verbose=1,

    return_dict=True

)

test_loss = float(
    test_results["loss"]
)

top3_accuracy = float(
    test_results["top3_accuracy"]
)


# ============================================================
# 16. MODEL PREDICTIONS
# ============================================================

print("\nGenerating Predictions...")

inference_start = time.time()

probabilities = model.predict(

    X_test,

    batch_size=BATCH_SIZE,

    verbose=1

)

inference_time = (
    time.time() - inference_start
)

y_pred = np.argmax(

    probabilities,

    axis=1

)

print("Predictions Generated Successfully!")


# ============================================================
# 17. CALCULATE PERFORMANCE METRICS
# ============================================================

accuracy = accuracy_score(

    y_test,

    y_pred

)

precision = precision_score(

    y_test,

    y_pred,

    average="macro",

    zero_division=0

)

recall = recall_score(

    y_test,

    y_pred,

    average="macro",

    zero_division=0

)

f1 = f1_score(

    y_test,

    y_pred,

    average="macro",

    zero_division=0

)


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred,

    labels=np.arange(NUM_CLASSES)

)


# ============================================================
# 19. CALCULATE MULTICLASS SPECIFICITY
# ============================================================

specificity_list = []

for class_id in range(NUM_CLASSES):

    true_positive = cm[
        class_id,
        class_id
    ]

    false_positive = (

        cm[:, class_id].sum()

        - true_positive

    )

    false_negative = (

        cm[class_id, :].sum()

        - true_positive

    )

    true_negative = (

        cm.sum()

        - true_positive

        - false_positive

        - false_negative

    )

    denominator = (
        true_negative + false_positive
    )

    if denominator > 0:

        class_specificity = (

            true_negative / denominator

        )

    else:

        class_specificity = 0.0

    specificity_list.append(
        class_specificity
    )

specificity = float(

    np.mean(
        specificity_list
    )

)


# ============================================================
# 20. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("DF-CNN GROUP-AWARE FINAL TEST RESULTS")
print("=" * 65)

print(
    f"Accuracy       : {accuracy * 100:.2f}%"
)

print(
    f"Precision      : {precision * 100:.2f}%"
)

print(
    f"Recall         : {recall * 100:.2f}%"
)

print(
    f"F1-Score       : {f1 * 100:.2f}%"
)

print(
    f"Specificity    : {specificity * 100:.2f}%"
)

print(
    f"Top-3 Accuracy : {top3_accuracy * 100:.2f}%"
)

print(
    f"\nTest Loss      : {test_loss:.4f}"
)

print(
    f"Parameters     : {model.count_params():,}"
)

print(
    f"Training Time  : {training_time:.2f} sec"
)

print(
    f"Inference Time : {inference_time:.2f} sec"
)

print(
    f"Best Epoch     : {best_epoch}"
)

print(
    f"Validation Acc : {validation_accuracy * 100:.2f}%"
)

print(
    f"Validation Loss: {validation_loss:.4f}"
)


# ============================================================
# 21. CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")

report_text = classification_report(

    y_test,

    y_pred,

    labels=np.arange(NUM_CLASSES),

    zero_division=0

)

print(report_text)

report_dict = classification_report(

    y_test,

    y_pred,

    labels=np.arange(NUM_CLASSES),

    output_dict=True,

    zero_division=0

)


# ============================================================
# 22. SAVE RESULTS AS JSON
# ============================================================

print("\nSaving Evaluation Metrics...")

results = {

    "model": "DF-CNN Group-Aware Baseline",

    "dataset": "GTSRB",

    "number_of_classes": NUM_CLASSES,

    "training_images": int(
        len(X_train)
    ),

    "validation_images": int(
        len(X_val)
    ),

    "testing_images": int(
        len(X_test)
    ),

    "shared_groups": int(
        len(shared_groups)
    ),

    "best_epoch": best_epoch,

    "total_epochs": int(
        len(history_dict["loss"])
    ),

    "validation_accuracy": validation_accuracy,

    "validation_loss": validation_loss,

    "accuracy": float(accuracy),

    "precision_macro": float(precision),

    "recall_macro": float(recall),

    "f1_macro": float(f1),

    "specificity_macro": float(specificity),

    "top3_accuracy": top3_accuracy,

    "test_loss": test_loss,

    "parameters": int(
        model.count_params()
    ),

    "training_time_seconds": float(
        training_time
    ),

    "inference_time_seconds": float(
        inference_time
    ),

    "batch_size": BATCH_SIZE,

    "learning_rate": LEARNING_RATE,

    "data_augmentation": {

        "rotation_range": 10,

        "zoom_range": 0.15,

        "width_shift_range": 0.10,

        "height_shift_range": 0.10,

        "shear_range_degrees": 15,

        "horizontal_flip": False,

        "vertical_flip": False

    }

}

with open(

    RESULT_DIR / "metrics.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        results,

        file,

        indent=4

    )

print("metrics.json Saved!")


# ============================================================
# 23. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history_dict
)

history_df.index = (
    history_df.index + 1
)

history_df.index.name = "Epoch"

history_df.to_csv(

    RESULT_DIR / "training_history.csv"

)

print("training_history.csv Saved!")


# ============================================================
# 24. SAVE CLASSIFICATION REPORT
# ============================================================

report_df = pd.DataFrame(

    report_dict

).transpose()

report_df.to_csv(

    RESULT_DIR / "classification_report.csv"

)

with open(

    RESULT_DIR / "classification_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(
        report_text
    )

print("Classification Reports Saved!")


# ============================================================
# 25. SAVE CONFUSION MATRIX DATA
# ============================================================

cm_df = pd.DataFrame(

    cm,

    index=[
        f"True_{i}" for i in range(NUM_CLASSES)
    ],

    columns=[
        f"Pred_{i}" for i in range(NUM_CLASSES)
    ]

)

cm_df.to_csv(

    RESULT_DIR / "confusion_matrix.csv"

)

print("Confusion Matrix CSV Saved!")


# ============================================================
# 26. PLOT ACCURACY GRAPH
# ============================================================

print("\nGenerating Training Graphs...")

epochs_range = range(

    1,

    len(history_dict["accuracy"]) + 1

)

plt.figure(
    figsize=(10, 6)
)

plt.plot(

    epochs_range,

    history_dict["accuracy"],

    label="Training Accuracy",

    linewidth=2

)

plt.plot(

    epochs_range,

    history_dict["val_accuracy"],

    label="Validation Accuracy",

    linewidth=2

)

plt.title(

    "DF-CNN Group-Aware - Accuracy"

)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(

    RESULT_DIR / "accuracy.png",

    dpi=200

)

plt.close()

print("Accuracy Graph Saved!")


# ============================================================
# 27. PLOT LOSS GRAPH
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(

    epochs_range,

    history_dict["loss"],

    label="Training Loss",

    linewidth=2

)

plt.plot(

    epochs_range,

    history_dict["val_loss"],

    label="Validation Loss",

    linewidth=2

)

plt.title(

    "DF-CNN Group-Aware - Loss"

)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(

    RESULT_DIR / "loss.png",

    dpi=200

)

plt.close()

print("Loss Graph Saved!")


# ============================================================
# 28. PLOT CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(14, 12)
)

plt.imshow(

    cm,

    interpolation="nearest",

    cmap="Blues"

)

plt.title(

    "DF-CNN Group-Aware - Confusion Matrix"

)

plt.xlabel("Predicted Class")

plt.ylabel("True Class")

plt.xticks(

    range(NUM_CLASSES),

    fontsize=6

)

plt.yticks(

    range(NUM_CLASSES),

    fontsize=6

)

plt.colorbar()

plt.tight_layout()

plt.savefig(

    RESULT_DIR / "confusion_matrix.png",

    dpi=200

)

plt.close()

print("Confusion Matrix Graph Saved!")


# ============================================================
# 29. PLOT LEARNING RATE
# ============================================================

if "learning_rate" in history_dict:

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(

        epochs_range,

        history_dict["learning_rate"],

        label="Learning Rate",

        linewidth=2

    )

    plt.title(
        "DF-CNN Learning Rate Schedule"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Learning Rate")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(

        RESULT_DIR / "learning_rate.png",

        dpi=200

    )

    plt.close()

    print("Learning Rate Graph Saved!")


# ============================================================
# 30. SAVE TEXT SUMMARY
# ============================================================

summary_text = f"""
============================================================
SMART TRAFFIC SIGN RECOGNITION
DF-CNN GROUP-AWARE BASELINE
============================================================

DATASET
------------------------------------------------------------
Dataset: GTSRB
Classes: {NUM_CLASSES}

Train Images: {len(X_train)}
Validation Images: {len(X_val)}
Test Images: {len(X_test)}

Shared Train/Validation Groups: {len(shared_groups)}

ARCHITECTURE
------------------------------------------------------------
Input: 30 x 30 x 3

Conv2D: 32 Filters
MaxPooling2D

Conv2D: 64 Filters
MaxPooling2D

Conv2D: 128 Filters
MaxPooling2D

Flatten
Dense: 128
Dropout: 0.5
Softmax: 43 Classes

Parameters: {model.count_params():,}

TRAINING
------------------------------------------------------------
Optimizer: Adam
Learning Rate: {LEARNING_RATE}
Batch Size: {BATCH_SIZE}
Maximum Epochs: {EPOCHS}

Completed Epochs: {len(history_dict["loss"])}
Best Epoch: {best_epoch}

Training Time: {training_time:.2f} seconds

VALIDATION
------------------------------------------------------------
Validation Accuracy: {validation_accuracy * 100:.2f}%
Validation Loss: {validation_loss:.4f}

FINAL TEST RESULTS
------------------------------------------------------------
Accuracy: {accuracy * 100:.2f}%
Precision: {precision * 100:.2f}%
Recall: {recall * 100:.2f}%
F1-Score: {f1 * 100:.2f}%
Specificity: {specificity * 100:.2f}%
Top-3 Accuracy: {top3_accuracy * 100:.2f}%

Test Loss: {test_loss:.4f}
Inference Time: {inference_time:.2f} seconds

============================================================
"""

with open(

    RESULT_DIR / "summary.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(
        summary_text
    )

print("Summary Saved!")


# ============================================================
# 31. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("DF-CNN GROUP-AWARE COMPLETED SUCCESSFULLY!")
print("=" * 65)

print(
    f"\nBest Epoch: {best_epoch}"
)

print(
    f"Validation Accuracy: "
    f"{validation_accuracy * 100:.2f}%"
)

print(
    f"Test Accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Macro F1-Score: "
    f"{f1 * 100:.2f}%"
)

print(
    f"Shared Groups: {len(shared_groups)}"
)

print("\nMODEL SAVED TO:")
print(MODEL_PATH)

print("\nRESULTS SAVED TO:")
print(RESULT_DIR)

print("\nALL TASKS COMPLETED!")
