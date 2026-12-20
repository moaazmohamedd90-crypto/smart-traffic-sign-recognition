
# ============================================================
# SMART TRAFFIC SIGN RECOGNITION
# AI303 - NEURAL NETWORKS
#
# MODEL 4: EFFICIENTNET-B0
# TRANSFER LEARNING + FINE-TUNING
#
# Dataset: GTSRB - Group-Aware
# Seed: 42
# Pretrained Weights: ImageNet
# Classes: 43
#
# Features:
# - No dataset modification
# - Internal resizing: 30x30 -> 224x224
# - Correct EfficientNet pixel scaling
# - Training-only augmentation
# - Two-stage transfer learning
# - EarlyStopping
# - ReduceLROnPlateau
# - Best ModelCheckpoint
# - Automatic load without retraining
# - Joblib configuration
# - Evaluation and saved reports
# ============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "group_aware_data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "efficientnet_b0"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "efficientnet_b0.keras"
METRICS_PATH = RESULT_DIR / "metrics.json"
SUMMARY_PATH = RESULT_DIR / "summary.txt"
CONFIG_PATH = RESULT_DIR / "model_config.joblib"

SEED = 42
NUM_CLASSES = 43

INPUT_SHAPE = (30, 30, 3)
TARGET_SIZE = (224, 224)

BATCH_SIZE = 16

HEAD_EPOCHS = 12
FINE_TUNE_EPOCHS = 20

HEAD_LR = 0.001
FINE_TUNE_LR = 0.00001

FINE_TUNE_LAST_N = 25
DROPOUT_RATE = 0.30

# True = intentionally train from scratch again.
FORCE_RETRAIN = False

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("=" * 65)
print("SMART TRAFFIC SIGN RECOGNITION")
print("EFFICIENTNET-B0 - TRANSFER LEARNING")
print("=" * 65)

# ============================================================
# 2. AUTOMATIC SAVED RESULTS
# ============================================================

if (
    MODEL_PATH.exists()
    and METRICS_PATH.exists()
    and SUMMARY_PATH.exists()
    and not FORCE_RETRAIN
):
    print("\nSaved model and results found!")
    print("Training skipped. No epochs required.\n")

    print(SUMMARY_PATH.read_text(encoding="utf-8"))

    print("Model:", MODEL_PATH)
    print("Results:", RESULT_DIR)

    raise SystemExit(0)

# ============================================================
# 3. CHECK DATA FILES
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
    filepath = DATA_DIR / filename

    if not filepath.is_file():
        raise FileNotFoundError(
            f"Missing dataset file: {filepath}"
        )

print("\nDataset files verified.")

# ============================================================
# 4. LOAD GROUP-AWARE DATASET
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
    assert X.shape[1:] == INPUT_SHAPE
    assert len(X) == len(y)
    assert len(np.unique(y)) == NUM_CLASSES
    assert np.min(y) >= 0
    assert np.max(y) < NUM_CLASSES

# Our saved dataset is already scaled to [0,1].
# EfficientNetB0 from tf.keras.applications expects
# [0,255] because it contains internal preprocessing.
# We will multiply pixels by 255 inside the model.

for name, X in [
    ("train", X_train),
    ("val", X_val),
    ("test", X_test)
]:
    minimum = float(np.min(X))
    maximum = float(np.max(X))

    print(
        f"{name} pixel range: "
        f"{minimum:.4f} to {maximum:.4f}"
    )

    assert minimum >= -0.0001
    assert maximum <= 1.0001

print("\nPixel scaling verified.")

# ============================================================
# 5. GROUP LEAKAGE VERIFICATION
# ============================================================

print("\nChecking Group Leakage...")

train_df = pd.read_csv(DATA_DIR / "train_split.csv")
val_df = pd.read_csv(DATA_DIR / "val_split.csv")

train_groups = set(train_df["Group"].astype(str))
val_groups = set(val_df["Group"].astype(str))

shared_groups = train_groups & val_groups

train_paths = set(train_df["Path"].astype(str))
val_paths = set(val_df["Path"].astype(str))

shared_paths = train_paths & val_paths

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

print("Shared Groups:", len(shared_groups))
print("Shared Image Paths:", len(shared_paths))
print("GROUP-AWARE SPLIT VERIFIED!")

# ============================================================
# 6. SAVE CONFIGURATION
# ============================================================

configuration = {
    "model": "EfficientNet-B0",
    "dataset": "GTSRB",
    "seed": SEED,
    "pretrained_weights": "imagenet",
    "input_shape": INPUT_SHAPE,
    "resized_shape": TARGET_SIZE + (3,),
    "num_classes": NUM_CLASSES,
    "batch_size": BATCH_SIZE,
    "head_epochs": HEAD_EPOCHS,
    "fine_tune_epochs": FINE_TUNE_EPOCHS,
    "head_learning_rate": HEAD_LR,
    "fine_tune_learning_rate": FINE_TUNE_LR,
    "fine_tune_last_n": FINE_TUNE_LAST_N,
    "dropout": DROPOUT_RATE,
    "data_augmentation": True,
    "early_stopping": True,
    "model_checkpoint": True
}

joblib.dump(configuration, CONFIG_PATH)

# ============================================================
# 7. MODEL CREATION
# ============================================================

def build_model():

    print("\nBuilding EfficientNet-B0...")

    inputs = layers.Input(
        shape=INPUT_SHAPE,
        name="traffic_sign_input"
    )

    # ----------------------------------------
    # TRAINING-ONLY DATA AUGMENTATION
    # ----------------------------------------

    augmentation = models.Sequential([
        layers.RandomRotation(
            factor=8 / 360,
            seed=SEED
        ),

        layers.RandomZoom(
            height_factor=0.10,
            width_factor=0.10,
            seed=SEED
        ),

        layers.RandomTranslation(
            height_factor=0.08,
            width_factor=0.08,
            seed=SEED
        )
    ], name="training_augmentation")

    x = augmentation(inputs)

    # ----------------------------------------
    # RESIZING: 30x30 -> 224x224
    # ----------------------------------------

    x = layers.Resizing(
        TARGET_SIZE[0],
        TARGET_SIZE[1],
        interpolation="bilinear",
        name="image_resizing"
    )(x)

    # ----------------------------------------
    # RESTORE PIXEL SCALE [0,255]
    # ----------------------------------------

    x = layers.Rescaling(
        scale=255.0,
        name="restore_pixel_scale"
    )(x)

    # ----------------------------------------
    # PRETRAINED EFFICIENTNET
    # ----------------------------------------

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg"
    )

    # Stage 1: freeze entire backbone.
    backbone.trainable = False

    # Keep BatchNorm inference behavior.
    features = backbone(x, training=False)

    # ----------------------------------------
    # CLASSIFICATION HEAD
    # ----------------------------------------

    x = layers.Dropout(
        DROPOUT_RATE,
        name="classifier_dropout"
    )(features)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="traffic_sign_classes"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="GTSRB_EfficientNet_B0"
    )

    return model, backbone


# ============================================================
# 8. COMPILE HELPER
# ============================================================

def compile_model(model, learning_rate):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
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


# ============================================================
# 9. CALLBACK HELPER
# ============================================================

def create_callbacks(
    stage,
    patience,
    initial_best=None
):

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        initial_value_threshold=initial_best,
        verbose=1
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )

    return [
        checkpoint,
        early_stop,
        reduce_lr
    ]


# ============================================================
# 10. TRAIN OR LOAD MODEL
# ============================================================

history_records = []
training_time = 0.0

head_best_epoch = None
fine_best_epoch = None

head_completed = 0
fine_completed = 0

previous_metrics = {}

if METRICS_PATH.exists():
    with open(
        METRICS_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        previous_metrics = json.load(f)

if MODEL_PATH.exists() and not FORCE_RETRAIN:

    print("\nLoading existing trained EfficientNet-B0...")
    print("No training required.")

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    training_time = previous_metrics.get(
        "training_time_seconds", 0.0
    )

    head_best_epoch = previous_metrics.get(
        "head_best_epoch"
    )

    fine_best_epoch = previous_metrics.get(
        "fine_tune_best_epoch"
    )

    head_completed = previous_metrics.get(
        "head_completed_epochs", 0
    )

    fine_completed = previous_metrics.get(
        "fine_tune_completed_epochs", 0
    )

else:

    model, backbone = build_model()

    # ========================================================
    # STAGE 1 - FEATURE EXTRACTION
    # ========================================================

    print("\n" + "=" * 60)
    print("STAGE 1: FEATURE EXTRACTION")
    print("=" * 60)

    print("EfficientNet backbone: FROZEN")
    print("Training classifier head only.")

    compile_model(
        model,
        learning_rate=HEAD_LR
    )

    model.summary()

    start_time = time.time()

    history_head = model.fit(
        X_train,
        y_train,

        validation_data=(X_val, y_val),

        batch_size=BATCH_SIZE,
        epochs=HEAD_EPOCHS,
        shuffle=True,

        callbacks=create_callbacks(
            stage="head",
            patience=4
        ),

        verbose=1
    )

    head_completed = len(
        history_head.history["loss"]
    )

    head_best_epoch = int(
        np.argmin(
            history_head.history["val_loss"]
        ) + 1
    )

    print("\nStage 1 Completed!")
    print("Best Head Epoch:", head_best_epoch)

    for i in range(head_completed):
        row = {
            "stage": "feature_extraction",
            "epoch": i + 1
        }

        for key, values in history_head.history.items():
            row[key] = float(values[i])

        history_records.append(row)

    # Stage 1 best checkpoint was saved to disk.
    # Stage 2 must start from that checkpoint.

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    stage1_eval = model.evaluate(
        X_val,
        y_val,
        batch_size=BATCH_SIZE,
        return_dict=True,
        verbose=0
    )

    stage1_best_val_loss = float(
        stage1_eval["loss"]
    )

    print(
        "Stage 1 Best Validation Loss:",
        f"{stage1_best_val_loss:.5f}"
    )

    # ========================================================
    # STAGE 2 - FINE TUNING
    # ========================================================

    print("\n" + "=" * 60)
    print("STAGE 2: FINE-TUNING")
    print("=" * 60)

    backbone = model.get_layer(
        "efficientnetb0"
    )

    backbone.trainable = True

    # Freeze all except last N backbone layers.
    for layer in backbone.layers:
        layer.trainable = False

    for layer in backbone.layers[-FINE_TUNE_LAST_N:]:

        # Keep BatchNorm frozen.
        if not isinstance(
            layer,
            layers.BatchNormalization
        ):
            layer.trainable = True

    trainable_backbone = sum(
        int(layer.trainable)
        for layer in backbone.layers
    )

    print(
        "Trainable Backbone Layers:",
        trainable_backbone
    )

    print(
        "Fine-Tuning Learning Rate:",
        FINE_TUNE_LR
    )

    # Recompile after changing trainable layers.
    compile_model(
        model,
        learning_rate=FINE_TUNE_LR
    )

    history_fine = model.fit(
        X_train,
        y_train,

        validation_data=(X_val, y_val),

        batch_size=BATCH_SIZE,
        epochs=FINE_TUNE_EPOCHS,
        shuffle=True,

        callbacks=create_callbacks(
            stage="fine_tuning",
            patience=6,
            initial_best=stage1_best_val_loss
        ),

        verbose=1
    )

    fine_completed = len(
        history_fine.history["loss"]
    )

    fine_best_epoch = int(
        np.argmin(
            history_fine.history["val_loss"]
        ) + 1
    )

    training_time = time.time() - start_time

    for i in range(fine_completed):
        row = {
            "stage": "fine_tuning",
            "epoch": head_completed + i + 1
        }

        for key, values in history_fine.history.items():
            row[key] = float(values[i])

        history_records.append(row)

    # The checkpoint contains the best model across
    # Stage 1 and Stage 2 (based on validation loss).

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    print("\nTraining Completed!")
    print("Stage 1 Epochs:", head_completed)
    print("Stage 2 Epochs:", fine_completed)
    print("Training Time:", round(training_time, 2))

    # ========================================================
    # SAVE HISTORY AND GRAPHS
    # ========================================================

    history_df = pd.DataFrame(
        history_records
    )

    history_df.to_csv(
        RESULT_DIR / "training_history.csv",
        index=False
    )

    for metric, filename in [
        ("accuracy", "accuracy.png"),
        ("loss", "loss.png")
    ]:

        plt.figure(figsize=(10, 6))

        plt.plot(
            history_df["epoch"],
            history_df[metric],
            label="Training"
        )

        plt.plot(
            history_df["epoch"],
            history_df["val_" + metric],
            label="Validation"
        )

        plt.axvline(
            head_completed + 0.5,
            color="gray",
            linestyle="--",
            label="Fine-Tuning Starts"
        )

        plt.title(
            f"EfficientNet-B0 - {metric.title()}"
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / filename,
            dpi=200
        )

        plt.close()

    if "learning_rate" in history_df.columns:

        plt.figure(figsize=(10, 5))

        plt.plot(
            history_df["epoch"],
            history_df["learning_rate"]
        )

        plt.title("EfficientNet-B0 Learning Rate")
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
# 11. VALIDATION EVALUATION
# ============================================================

print("\nEvaluating Validation Dataset...")

validation_results = model.evaluate(
    X_val,
    y_val,
    batch_size=BATCH_SIZE,
    verbose=0,
    return_dict=True
)

val_accuracy = float(
    validation_results["accuracy"]
)

val_loss = float(
    validation_results["loss"]
)

print(
    f"Validation Accuracy: {val_accuracy * 100:.2f}%"
)

print(
    f"Validation Loss: {val_loss:.4f}"
)

# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================

# Treat the official Test set as a final evaluation.
# Do not tune the model using these test results.

print("\nEvaluating Official Test Dataset...")

test_results = model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=1,
    return_dict=True
)

start_inference = time.time()

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

inference_time = (
    time.time() - start_inference
)

y_pred = np.argmax(
    probabilities,
    axis=1
)

# ============================================================
# 13. EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_test, y_pred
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

    if tn + fp > 0:
        specificities.append(
            tn / (tn + fp)
        )
    else:
        specificities.append(0.0)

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
# 14. CLASSIFICATION REPORT
# ============================================================

report_text = classification_report(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report_text)

(
    RESULT_DIR / "classification_report.txt"
).write_text(
    report_text,
    encoding="utf-8"
)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    RESULT_DIR / "classification_report.csv"
)

# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

pd.DataFrame(
    cm,
    index=[
        f"True_{i}"
        for i in range(NUM_CLASSES)
    ],
    columns=[
        f"Pred_{i}"
        for i in range(NUM_CLASSES)
    ]
).to_csv(
    RESULT_DIR / "confusion_matrix.csv"
)

plt.figure(figsize=(14, 12))

plt.imshow(
    cm,
    cmap="Blues",
    interpolation="nearest"
)

plt.title("EfficientNet-B0 Confusion Matrix")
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

# ============================================================
# 16. SAVE METRICS
# ============================================================

metrics = {
    "model": "EfficientNet-B0",
    "dataset": "GTSRB",
    "pretrained_weights": "ImageNet",
    "seed": SEED,
    "train_images": int(len(X_train)),
    "validation_images": int(len(X_val)),
    "test_images": int(len(X_test)),
    "shared_groups": int(len(shared_groups)),
    "parameters": int(model.count_params()),
    "head_completed_epochs": int(head_completed),
    "fine_tune_completed_epochs": int(fine_completed),
    "head_best_epoch": head_best_epoch,
    "fine_tune_best_epoch": fine_best_epoch,
    "validation_accuracy": float(val_accuracy),
    "validation_loss": float(val_loss),
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "specificity_macro": float(specificity),
    "top3_accuracy": float(top3_accuracy),
    "test_loss": float(test_loss),
    "training_time_seconds": float(training_time),
    "inference_time_seconds": float(inference_time)
}

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metrics,
        f,
        indent=4
    )

# ============================================================
# 17. FINAL SUMMARY
# ============================================================

summary = f"""
============================================================
SMART TRAFFIC SIGN RECOGNITION
EFFICIENTNET-B0 - TRANSFER LEARNING
============================================================

DATASET
------------------------------------------------------------
Dataset: GTSRB
Classes: {NUM_CLASSES}

Training Images: {len(X_train)}
Validation Images: {len(X_val)}
Testing Images: {len(X_test)}

Shared Groups: {len(shared_groups)}

ARCHITECTURE
------------------------------------------------------------
Input: 30 x 30 x 3

Training-only Data Augmentation
Resize: 30 x 30 -> 224 x 224
Pixel Scale: 0-1 -> 0-255

Backbone: EfficientNet-B0
Pretrained Weights: ImageNet
Global Average Pooling

Dropout: {DROPOUT_RATE}
Dense Softmax: 43 Classes

Parameters: {model.count_params():,}

TRAINING
------------------------------------------------------------
Random Seed: {SEED}
Optimizer: Adam
Batch Size: {BATCH_SIZE}

Stage 1:
Feature Extraction
Initial LR: {HEAD_LR}
Completed Epochs: {head_completed}
Best Epoch: {head_best_epoch}

Stage 2:
Fine-Tuning
Initial LR: {FINE_TUNE_LR}
Completed Epochs: {fine_completed}
Best Epoch: {fine_best_epoch}

EarlyStopping: Enabled
ModelCheckpoint: Enabled
ReduceLROnPlateau: Enabled

Training Time: {training_time:.2f} seconds

VALIDATION RESULTS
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

print(summary)

print("EFFICIENTNET-B0 COMPLETED SUCCESSFULLY!")

print("\nModel Saved To:")
print(MODEL_PATH)

print("\nResults Saved To:")
print(RESULT_DIR)

print("\nNext runs will skip training automatically.")
