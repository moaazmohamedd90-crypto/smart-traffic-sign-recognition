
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

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "df_cnn_original"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)

NUM_CLASSES = 43
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0003

print("=" * 55)
print("SMART TRAFFIC SIGN RECOGNITION")
print("MODEL 2: DF-CNN PAPER REPRODUCTION")
print("=" * 55)

# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

print("\nLoading processed data...")

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

assert X_train.shape[1:] == (30, 30, 3)
assert X_val.shape[1:] == (30, 30, 3)
assert X_test.shape[1:] == (30, 30, 3)

# ==========================================
# 3. TRAINING DATA AUGMENTATION
# ==========================================

print("\nPreparing Data Augmentation...")

train_generator = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=15,
    fill_mode="nearest",
    horizontal_flip=False,
    vertical_flip=False
)

train_data = train_generator.flow(
    X_train,
    y_train,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

print("Data Augmentation Ready!")

# ==========================================
# 4. BUILD DF-CNN
# ==========================================

model = models.Sequential([
    layers.Input(shape=(30, 30, 3)),

    # Convolution Block 1
    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="valid"
    ),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 2
    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="valid"
    ),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 3
    layers.Conv2D(
        128, (3, 3),
        activation="relu",
        padding="valid"
    ),
    layers.MaxPooling2D((2, 2)),

    # Feature Representation
    layers.Flatten(),

    # Fully Connected Layer
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    # Classification
    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])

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

print("\nDF-CNN ARCHITECTURE")
model.summary()

# ==========================================
# 5. TRAINING CALLBACKS
# ==========================================

model_path = MODEL_DIR / "df_cnn_original.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(model_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# ==========================================
# 6. TRAIN DF-CNN
# ==========================================

print("\nStarting DF-CNN Training...")

start_time = time.time()

history = model.fit(
    train_data,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

print("\nTraining completed!")
print(f"Training Time: {training_time:.2f} sec")

# ==========================================
# 7. LOAD BEST MODEL
# ==========================================

model = tf.keras.models.load_model(
    str(model_path)
)

# ==========================================
# 8. VALIDATION RESULTS
# ==========================================

print("\nBest Model Validation Evaluation:")

val_results = model.evaluate(
    X_val, y_val, verbose=0,
    return_dict=True
)

print(
    f"Validation Accuracy: "
    f"{val_results['accuracy'] * 100:.2f}%"
)

# ==========================================
# 9. FINAL TEST EVALUATION
# ==========================================

# Run once for final reporting.
# Do not tune hyperparameters using test results.

print("\nEvaluating DF-CNN on Test Data...")

test_results = model.evaluate(
    X_test, y_test,
    verbose=1,
    return_dict=True
)

start_inference = time.time()

predictions = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

inference_time = time.time() - start_inference

y_pred = np.argmax(predictions, axis=1)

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

# ==========================================
# 10. MULTICLASS SPECIFICITY
# ==========================================

cm = confusion_matrix(
    y_test, y_pred,
    labels=np.arange(NUM_CLASSES)
)

specificities = []

for i in range(NUM_CLASSES):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    tn = cm.sum() - tp - fp - fn

    if (tn + fp) > 0:
        specificities.append(tn / (tn + fp))
    else:
        specificities.append(0.0)

specificity = np.mean(specificities)

# ==========================================
# 11. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)
print("DF-CNN FINAL TEST RESULTS")
print("=" * 55)

print(f"Accuracy    : {accuracy * 100:.2f}%")
print(f"Precision   : {precision * 100:.2f}%")
print(f"Recall      : {recall * 100:.2f}%")
print(f"F1-Score    : {f1 * 100:.2f}%")
print(f"Specificity : {specificity * 100:.2f}%")

print(
    f"Top-3 Accuracy: "
    f"{test_results['top3_accuracy'] * 100:.2f}%"
)

print(f"\nTest Loss      : {test_results['loss']:.4f}")
print(f"Parameters     : {model.count_params():,}")
print(f"Training Time  : {training_time:.2f} sec")
print(f"Inference Time : {inference_time:.2f} sec")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    labels=np.arange(NUM_CLASSES),
    zero_division=0
))

# ==========================================
# 12. SAVE METRICS
# ==========================================

results = {
    "model": "DF-CNN Paper Reproduction",
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "specificity_macro": float(specificity),
    "top3_accuracy": float(test_results["top3_accuracy"]),
    "test_loss": float(test_results["loss"]),
    "parameters": int(model.count_params()),
    "training_time_sec": float(training_time),
    "inference_time_sec": float(inference_time),
    "epochs_completed": len(history.history["loss"]),
    "best_val_accuracy": float(
        max(history.history["val_accuracy"])
    )
}

with open(
    RESULT_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

pd.DataFrame(
    history.history
).to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)

report = classification_report(
    y_test, y_pred,
    labels=np.arange(NUM_CLASSES),
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULT_DIR / "classification_report.csv"
)

# ==========================================
# 13. ACCURACY & LOSS GRAPHS
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("DF-CNN - Accuracy")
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

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("DF-CNN - Loss")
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

# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(13, 11))

plt.imshow(cm, interpolation="nearest")
plt.title("DF-CNN - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.colorbar()

plt.xticks(range(NUM_CLASSES), fontsize=6)
plt.yticks(range(NUM_CLASSES), fontsize=6)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=200
)
plt.close()

# ==========================================
# 15. FINAL MESSAGE
# ==========================================

print("\n" + "=" * 55)
print("DF-CNN COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nModel saved to:")
print(model_path)

print("\nResults saved to:")
print(RESULT_DIR)
