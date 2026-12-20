
# ============================================================
# SMART TRAFFIC SIGN RECOGNITION
# AI303 - NEURAL NETWORKS
#
# MODEL: BASIC CNN - GROUP AWARE + AUGMENTATION
#
# Random Seed: 42
# Group Leakage Check
# Data Augmentation
# Early Stopping
# Best Model Checkpoint
# Auto Load Saved Model
# Joblib Configuration
# Evaluation and Reports
# ============================================================

from pathlib import Path
import random
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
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
# 1. SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "group_aware_data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "basic_cnn_group_aware"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "basic_cnn_group_aware.keras"
METRICS_PATH = RESULT_DIR / "metrics.json"
SUMMARY_PATH = RESULT_DIR / "summary.txt"
JOBLIB_PATH = RESULT_DIR / "model_config.joblib"

SEED = 42
NUM_CLASSES = 43
IMAGE_SHAPE = (30, 30, 3)

BATCH_SIZE = 64
MAX_EPOCHS = 50
LEARNING_RATE = 0.001

# False = use saved model if available.
# True = intentionally train again.
FORCE_RETRAIN = False

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("=" * 60)
print("SMART TRAFFIC SIGN RECOGNITION")
print("BASIC CNN - GROUP AWARE + AUGMENTATION")
print("=" * 60)

# ============================================================
# 2. AUTO LOAD PREVIOUS RESULTS
# ============================================================

if (
    MODEL_PATH.exists()
    and METRICS_PATH.exists()
    and SUMMARY_PATH.exists()
    and not FORCE_RETRAIN
):

    print("\nSaved Model Found!")
    print("Training Skipped - No Epochs Required!")
    print("\nMODEL RESULTS\n")

    print(
        SUMMARY_PATH.read_text(
            encoding="utf-8"
        )
    )

    print("Saved model:", MODEL_PATH)
    print("No training or new evaluation performed.")

    raise SystemExit(0)

# ============================================================
# 3. CHECK DATASET
# ============================================================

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
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

print("\nDataset files verified!")

# ============================================================
# 4. LOAD DATA
# ============================================================

print("\nLoading Group-Aware Dataset...")

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

for X, y in [
    (X_train, y_train),
    (X_val, y_val),
    (X_test, y_test)
]:
    assert X.shape[1:] == IMAGE_SHAPE
    assert len(X) == len(y)
    assert len(np.unique(y)) == NUM_CLASSES

print("\nDataset Loaded Successfully!")

# ============================================================
# 5. VERIFY GROUP LEAKAGE
# ============================================================

print("\nChecking Data Leakage...")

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

shared_groups = train_groups & val_groups

shared_paths = (
    set(train_df["Path"].astype(str))
    &
    set(val_df["Path"].astype(str))
)

print("Training Groups:", len(train_groups))
print("Validation Groups:", len(val_groups))
print("Shared Groups:", len(shared_groups))
print("Shared Paths:", len(shared_paths))

assert len(shared_groups) == 0
assert len(shared_paths) == 0

assert len(train_df) == len(y_train)
assert len(val_df) == len(y_val)

assert np.array_equal(
    train_df["ClassId"].to_numpy(),
    y_train
)

assert np.array_equal(
    val_df["ClassId"].to_numpy(),
    y_val
)

print("\nGROUP LEAKAGE CHECK PASSED!")

# ============================================================
# 6. JOBLIB CONFIGURATION
# ============================================================

config = {
    "model": "Basic CNN Group-Aware Augmented",
    "seed": SEED,
    "classes": NUM_CLASSES,
    "image_shape": IMAGE_SHAPE,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "augmentation": {
        "rotation_range": 10,
        "zoom_range": 0.15,
        "width_shift_range": 0.10,
        "height_shift_range": 0.10,
        "shear_range": 15,
        "horizontal_flip": False,
        "vertical_flip": False
    },
    "early_stopping": {
        "monitor": "val_loss",
        "patience": 7,
        "restore_best_weights": True
    }
}

# Joblib stores configuration, not Keras weights.
joblib.dump(config, JOBLIB_PATH)

print("\nJoblib Configuration Saved!")

# ============================================================
# 7. LOAD MODEL OR TRAIN FROM SCRATCH
# ============================================================

history = None
training_time = 0.0

previous_metrics = {}

if METRICS_PATH.exists():
    with open(
        METRICS_PATH, "r", encoding="utf-8"
    ) as file:
        previous_metrics = json.load(file)

best_epoch = previous_metrics.get("best_epoch")
completed_epochs = previous_metrics.get("completed_epochs")

if MODEL_PATH.exists() and not FORCE_RETRAIN:

    print("\nLoading Existing Trained Model...")
    print("No Training Required!")

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    training_time = previous_metrics.get(
        "training_time_sec", 0.0
    )

else:

    # ========================================================
    # 8. DATA AUGMENTATION
    # ========================================================

    print("\nPreparing Data Augmentation...")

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
        seed=SEED
    )

    print("Data Augmentation Ready!")

    # ========================================================
    # 9. BUILD BASIC CNN
    # ========================================================

    model = models.Sequential([
        layers.Input(shape=IMAGE_SHAPE),

        layers.Conv2D(
            32, (3, 3),
            padding="same",
            activation="relu"
        ),

        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
            64, (3, 3),
            padding="same",
            activation="relu"
        ),

        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(0.5),

        layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )
    ], name="Basic_CNN_Group_Aware")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(
                k=3,
                name="top3_accuracy"
            )
        ]
    )

    print("\nBASIC CNN ARCHITECTURE")
    model.summary()

    # ========================================================
    # 10. CALLBACKS
    # ========================================================

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=7,
        min_delta=0.0001,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    callbacks = [
        checkpoint,
        early_stopping,
        reduce_lr
    ]

    # ========================================================
    # 11. TRAINING
    # ========================================================

    print("\nStarting Basic CNN Training...")

    start_time = time.time()

    history = model.fit(
        train_generator,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time

    completed_epochs = len(
        history.history["loss"]
    )

    best_epoch = int(
        np.argmin(
            history.history["val_loss"]
        ) + 1
    )

    print("\nTraining Completed!")
    print("Completed Epochs:", completed_epochs)
    print("Best Epoch:", best_epoch)

    # Load best saved model.
    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    # ========================================================
    # 12. SAVE TRAINING HISTORY
    # ========================================================

    history_df = pd.DataFrame(
        history.history
    )

    history_df.index = history_df.index + 1
    history_df.index.name = "Epoch"

    history_df.to_csv(
        RESULT_DIR / "training_history.csv"
    )

    # ========================================================
    # 13. ACCURACY GRAPH
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.plot(
        range(1, completed_epochs + 1),
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        range(1, completed_epochs + 1),
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Basic CNN - Group-Aware Accuracy")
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

    # ========================================================
    # 14. LOSS GRAPH
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.plot(
        range(1, completed_epochs + 1),
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        range(1, completed_epochs + 1),
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best Epoch: {best_epoch}"
    )

    plt.title("Basic CNN - Group-Aware Loss")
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

    # ========================================================
    # 15. LEARNING RATE GRAPH
    # ========================================================

    if "learning_rate" in history.history:

        plt.figure(figsize=(10, 5))

        plt.plot(
            range(1, completed_epochs + 1),
            history.history["learning_rate"]
        )

        plt.title("Learning Rate Schedule")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / "learning_rate.png",
            dpi=200
        )
        plt.close()

# ============================================================
# 16. VALIDATION EVALUATION
# ============================================================

print("\nEvaluating Validation Data...")

val_results = model.evaluate(
    X_val,
    y_val,
    batch_size=BATCH_SIZE,
    return_dict=True,
    verbose=0
)

val_accuracy = float(
    val_results["accuracy"]
)

val_loss = float(
    val_results["loss"]
)

# ============================================================
# 17. TEST EVALUATION
# ============================================================

# Test set is for final evaluation.
# Do not use these results to tune hyperparameters.

print("\nEvaluating Official Test Data...")

test_results = model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    return_dict=True,
    verbose=1
)

start_inference = time.time()

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

inference_time = time.time() - start_inference

y_pred = np.argmax(
    probabilities,
    axis=1
)

# ============================================================
# 18. PERFORMANCE METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES)
)

specificities = []

for i in range(NUM_CLASSES):

    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp

    tn = cm.sum() - tp - fp - fn

    specificity_i = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    specificities.append(specificity_i)

specificity = float(
    np.mean(specificities)
)

top3_accuracy = float(
    test_results["top3_accuracy"]
)

test_loss = float(
    test_results["loss"]
)

# ============================================================
# 19. CLASSIFICATION REPORT
# ============================================================

report_text = classification_report(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report_text)

with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report_text)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    output_dict=True,
    zero_division=0
)

pd.DataFrame(
    report_dict
).transpose().to_csv(
    RESULT_DIR / "classification_report.csv"
)

# ============================================================
# 20. CONFUSION MATRIX
# ============================================================

pd.DataFrame(
    cm,
    index=[f"True_{i}" for i in range(NUM_CLASSES)],
    columns=[f"Pred_{i}" for i in range(NUM_CLASSES)]
).to_csv(
    RESULT_DIR / "confusion_matrix.csv"
)

plt.figure(figsize=(14, 12))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.colorbar()
plt.title("Basic CNN - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")

plt.xticks(range(NUM_CLASSES), fontsize=6)
plt.yticks(range(NUM_CLASSES), fontsize=6)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()

# ============================================================
# 21. SAVE METRICS
# ============================================================

metrics = {
    "model": "Basic CNN Group-Aware Augmented",
    "dataset": "GTSRB",
    "seed": SEED,
    "train_images": len(X_train),
    "validation_images": len(X_val),
    "test_images": len(X_test),
    "shared_groups": len(shared_groups),
    "parameters": model.count_params(),
    "best_epoch": best_epoch,
    "completed_epochs": completed_epochs,
    "validation_accuracy": val_accuracy,
    "validation_loss": val_loss,
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "specificity_macro": specificity,
    "top3_accuracy": top3_accuracy,
    "test_loss": test_loss,
    "training_time_sec": training_time,
    "inference_time_sec": inference_time
}

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        metrics,
        file,
        indent=4
    )

# ============================================================
# 22. SAVE FULL SUMMARY
# ============================================================

summary = f"""
============================================================
SMART TRAFFIC SIGN RECOGNITION
BASIC CNN - GROUP AWARE + AUGMENTATION
============================================================

DATASET
------------------------------------------------------------
Dataset: GTSRB
Classes: {NUM_CLASSES}

Training Images: {len(X_train)}
Validation Images: {len(X_val)}
Testing Images: {len(X_test)}

Shared Groups: {len(shared_groups)}

MODEL ARCHITECTURE
------------------------------------------------------------
Input: 30 x 30 x 3

Conv2D: 32 Filters
MaxPooling2D

Conv2D: 64 Filters
MaxPooling2D

Flatten
Dense: 128
Dropout: 0.5
Softmax: 43 Classes

Parameters: {model.count_params():,}

TRAINING SETTINGS
------------------------------------------------------------
Random Seed: {SEED}
Optimizer: Adam
Learning Rate: {LEARNING_RATE}
Batch Size: {BATCH_SIZE}

Data Augmentation: Enabled
Early Stopping: Enabled
Monitor: val_loss
Patience: 7

Maximum Epochs: {MAX_EPOCHS}
Completed Epochs: {completed_epochs}
Best Epoch: {best_epoch}

Training Time: {training_time:.2f} seconds

VALIDATION
------------------------------------------------------------
Accuracy: {val_accuracy * 100:.2f}%
Loss: {val_loss:.4f}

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

SUMMARY_PATH.write_text(
    summary,
    encoding="utf-8"
)

# ============================================================
# 23. FINAL OUTPUT
# ============================================================

print(summary)

print("BASIC CNN COMPLETED SUCCESSFULLY!")

print("\nModel saved to:")
print(MODEL_PATH)

print("\nResults saved to:")
print(RESULT_DIR)

print("\nNext runs will skip training automatically.")
