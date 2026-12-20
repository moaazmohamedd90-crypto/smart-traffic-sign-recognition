
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PROJECT SETUP
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "basic_cnn"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)

IMG_SIZE = (30, 30, 3)
NUM_CLASSES = 43
BATCH_SIZE = 64
EPOCHS = 25

print("=" * 55)
print("SMART TRAFFIC SIGN RECOGNITION")
print("MODEL 1: BASIC CNN")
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

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

assert X_train.shape[1:] == IMG_SIZE
assert X_val.shape[1:] == IMG_SIZE
assert X_test.shape[1:] == IMG_SIZE

# ==========================================
# 3. BUILD BASIC CNN
# ==========================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=IMG_SIZE),

    # Block 1
    tf.keras.layers.Conv2D(
        32, (3, 3), padding="same",
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Block 2
    tf.keras.layers.Conv2D(
        64, (3, 3), padding="same",
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Classification
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        NUM_CLASSES, activation="softmax"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nMODEL ARCHITECTURE")
model.summary()

# ==========================================
# 4. TRAINING CALLBACKS
# ==========================================

model_path = MODEL_DIR / "basic_cnn.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(model_path),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        mode="max",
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
# 5. TRAIN MODEL
# ==========================================

print("\nStarting Basic CNN Training...")

start_time = time.time()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

print("\nTraining finished!")
print(f"Training Time: {training_time:.2f} seconds")

# ==========================================
# 6. LOAD BEST MODEL
# ==========================================

model = tf.keras.models.load_model(
    str(model_path)
)

# ==========================================
# 7. FINAL TEST EVALUATION
# ==========================================

print("\nEvaluating on Test Dataset...")

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=1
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

# Multiclass macro specificity (one-vs-rest)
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

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificities.append(specificity)

specificity = np.mean(specificities)

# ==========================================
# 8. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 55)
print("BASIC CNN FINAL TEST RESULTS")
print("=" * 55)

print(f"Accuracy    : {accuracy * 100:.2f}%")
print(f"Precision   : {precision * 100:.2f}%")
print(f"Recall      : {recall * 100:.2f}%")
print(f"F1-Score    : {f1 * 100:.2f}%")
print(f"Specificity : {specificity * 100:.2f}%")

print(f"\nTest Loss   : {test_loss:.4f}")
print(f"Parameters  : {model.count_params():,}")
print(f"Training Time  : {training_time:.2f} sec")
print(f"Inference Time : {inference_time:.2f} sec")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    zero_division=0
))

# ==========================================
# 9. SAVE RESULTS
# ==========================================

results = {
    "model": "Basic CNN",
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "specificity_macro": float(specificity),
    "test_loss": float(test_loss),
    "parameters": int(model.count_params()),
    "training_time_sec": float(training_time),
    "inference_time_sec": float(inference_time),
    "epochs_completed": len(history.history["loss"])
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
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    RESULT_DIR / "classification_report.csv"
)

# ==========================================
# 10. ACCURACY & LOSS GRAPHS
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Basic CNN - Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "accuracy.png",
    dpi=200
)
plt.close()

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Basic CNN - Loss")
plt.xlabel("Epochs")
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
# 11. CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(13, 11))

plt.imshow(cm, interpolation="nearest")
plt.title("Basic CNN - Confusion Matrix")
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
# 12. FINISH
# ==========================================

print("\n" + "=" * 55)
print("BASIC CNN COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nModel saved to:")
print(model_path)

print("\nResults saved to:")
print(RESULT_DIR)
