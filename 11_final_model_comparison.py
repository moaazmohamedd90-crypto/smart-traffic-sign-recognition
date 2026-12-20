
# ============================================================
# SMART TRAFFIC SIGN RECOGNITION
# AI303 - NEURAL NETWORKS
#
# PHASE 11: FINAL MODEL EVALUATION & COMPARISON
#
# Models:
# 1. Basic CNN Group-Aware
# 2. DF-CNN Group-Aware
# 3. DF-CNN Improved
# 4. EfficientNet-B0
#
# Features:
# - Read saved metrics
# - No model training
# - No epochs
# - Complete comparison table
# - Performance charts
# - Efficiency analysis
# - Generalization gap analysis
# - Training history analysis
# - Final English report
# ============================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR = RESULTS_DIR / "final_comparison"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# 2. MODELS CONFIGURATION
# ============================================================

MODELS = {
    "Basic CNN": "basic_cnn_group_aware",
    "DF-CNN": "df_cnn_group_aware",
    "EfficientNet-B0": "efficientnet_b0"
}

print("=" * 65)
print("SMART TRAFFIC SIGN RECOGNITION")
print("PHASE 11: FINAL MODEL COMPARISON")
print("=" * 65)

print("\nReading Saved Model Results...")
print("No Training Required!\n")

# ============================================================
# 3. SAFE VALUE HELPERS
# ============================================================

def get_value(data, *keys):
    for key in keys:
        value = data.get(key)

        if value is not None:
            return value

    return np.nan


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def as_percent(value):
    value = to_float(value)

    if pd.isna(value):
        return np.nan

    return value * 100


def format_percent(value):
    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def format_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:.{decimals}f}"


# ============================================================
# 4. LOAD MODEL METRICS
# ============================================================

records = []
histories = {}

for model_name, folder_name in MODELS.items():

    folder = RESULTS_DIR / folder_name

    metrics_path = folder / "metrics.json"
    history_path = folder / "training_history.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing metrics for {model_name}:\n"
            f"{metrics_path}"
        )

    with open(
        metrics_path,
        "r",
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    record = {
        "Model": model_name,

        "Train Images": get_value(
            metrics, "train_images"
        ),

        "Validation Images": get_value(
            metrics, "validation_images"
        ),

        "Test Images": get_value(
            metrics, "test_images"
        ),

        "Validation Accuracy (%)": as_percent(
            get_value(metrics, "validation_accuracy")
        ),

        "Test Accuracy (%)": as_percent(
            get_value(metrics, "accuracy", "test_accuracy")
        ),

        "Precision (%)": as_percent(
            get_value(metrics, "precision_macro")
        ),

        "Recall (%)": as_percent(
            get_value(metrics, "recall_macro")
        ),

        "F1-Score (%)": as_percent(
            get_value(metrics, "f1_macro")
        ),

        "Specificity (%)": as_percent(
            get_value(metrics, "specificity_macro")
        ),

        "Top-3 Accuracy (%)": as_percent(
            get_value(metrics, "top3_accuracy")
        ),

        "Validation Loss": get_value(
            metrics, "validation_loss"
        ),

        "Test Loss": get_value(
            metrics, "test_loss"
        ),

        "Parameters": get_value(
            metrics, "parameters"
        ),

        "Training Time (s)": get_value(
            metrics,
            "training_time_seconds",
            "training_time_sec"
        ),

        "Inference Time (s)": get_value(
            metrics,
            "inference_time_seconds",
            "inference_time_sec"
        ),

        "Shared Groups": get_value(
            metrics, "shared_groups"
        )
    }

    # EfficientNet has two training stages.
    if model_name == "EfficientNet-B0":

        head_epochs = get_value(
            metrics,
            "head_completed_epochs"
        )

        fine_epochs = get_value(
            metrics,
            "fine_tune_completed_epochs"
        )

        if (
            not pd.isna(to_float(head_epochs))
            and not pd.isna(to_float(fine_epochs))
        ):
            record["Completed Epochs"] = (
                int(head_epochs) + int(fine_epochs)
            )
        else:
            record["Completed Epochs"] = np.nan

        record["Best Epoch"] = get_value(
            metrics,
            "fine_tune_best_epoch"
        )

    else:

        record["Completed Epochs"] = get_value(
            metrics,
            "completed_epochs"
        )

        record["Best Epoch"] = get_value(
            metrics,
            "best_epoch"
        )

    records.append(record)

    if history_path.exists():

        history = pd.read_csv(history_path)

        # Old experiments may save the epoch in the index.
        if "Epoch" not in history.columns:
            if "epoch" in history.columns:
                history["Epoch"] = history["epoch"]
            elif "Unnamed: 0" in history.columns:
                history["Epoch"] = history["Unnamed: 0"]
            else:
                history["Epoch"] = (
                    np.arange(len(history)) + 1
                )

        histories[model_name] = history

    print(f"[LOADED] {model_name}")

# ============================================================
# 5. BUILD COMPARISON TABLE
# ============================================================

df = pd.DataFrame(records)

df["Validation-Test Gap (pp)"] = (
    df["Validation Accuracy (%)"]
    - df["Test Accuracy (%)"]
)

df["Absolute Gap (pp)"] = (
    df["Validation-Test Gap (pp)"].abs()
)

df["Validation-Test Loss Gap"] = (
    df["Test Loss"]
    - df["Validation Loss"]
)

# Important:
# Validation-Test gap is NOT identical to
# Training-Validation overfitting gap.

df.to_csv(
    OUTPUT_DIR / "all_models_comparison.csv",
    index=False
)

df.to_excel(
    OUTPUT_DIR / "all_models_comparison.xlsx",
    index=False
)

print("\n" + "=" * 65)
print("COMPLETE MODEL COMPARISON")
print("=" * 65)

display_columns = [
    "Model",
    "Validation Accuracy (%)",
    "Test Accuracy (%)",
    "Precision (%)",
    "Recall (%)",
    "F1-Score (%)",
    "Parameters"
]

print(
    df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# ============================================================
# 6. GENERAL PLOTTING FUNCTION
# ============================================================

def create_bar_chart(
    columns,
    title,
    ylabel,
    filename,
    percentage=False
):

    plot_df = df.set_index("Model")[columns]

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.75
    )

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")

    ax.tick_params(
        axis="x",
        rotation=15
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    if percentage:
        ax.set_ylim(0, 105)

    ax.legend(loc="best")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=200
    )

    plt.close()


# ============================================================
# 7. VALIDATION VS TEST ACCURACY
# ============================================================

create_bar_chart(
    columns=[
        "Validation Accuracy (%)",
        "Test Accuracy (%)"
    ],
    title="Validation vs Test Accuracy",
    ylabel="Accuracy (%)",
    filename="01_accuracy_comparison.png",
    percentage=True
)

# ============================================================
# 8. PRECISION / RECALL / F1
# ============================================================

create_bar_chart(
    columns=[
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)"
    ],
    title="Precision, Recall and F1-Score Comparison",
    ylabel="Score (%)",
    filename="02_precision_recall_f1.png",
    percentage=True
)

# ============================================================
# 9. SPECIFICITY AND TOP-3
# ============================================================

create_bar_chart(
    columns=[
        "Specificity (%)",
        "Top-3 Accuracy (%)"
    ],
    title="Specificity and Top-3 Accuracy",
    ylabel="Score (%)",
    filename="03_specificity_top3.png",
    percentage=True
)

# ============================================================
# 10. VALIDATION VS TEST LOSS
# ============================================================

create_bar_chart(
    columns=[
        "Validation Loss",
        "Test Loss"
    ],
    title="Validation vs Test Loss",
    ylabel="Loss",
    filename="04_loss_comparison.png"
)

# ============================================================
# 11. PARAMETER COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    df["Model"],
    df["Parameters"] / 1_000_000
)

plt.title("Model Parameter Comparison")
plt.xlabel("Model")
plt.ylabel("Parameters (Millions)")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_parameters.png",
    dpi=200
)

plt.close()

# ============================================================
# 12. TRAINING TIME COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    df["Model"],
    df["Training Time (s)"] / 60
)

plt.title("Total Training Time Comparison")
plt.xlabel("Model")
plt.ylabel("Training Time (Minutes)")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_training_time.png",
    dpi=200
)

plt.close()

# ============================================================
# 13. INFERENCE TIME COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    df["Model"],
    df["Inference Time (s)"]
)

plt.title("Total Test Inference Time")
plt.xlabel("Model")
plt.ylabel("Time (Seconds)")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_inference_time.png",
    dpi=200
)

plt.close()

# ============================================================
# 14. VALIDATION-TEST GENERALIZATION GAP
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    df["Model"],
    df["Absolute Gap (pp)"]
)

plt.title("Absolute Validation-Test Accuracy Gap")
plt.xlabel("Model")
plt.ylabel("Gap (Percentage Points)")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "08_generalization_gap.png",
    dpi=200
)

plt.close()

# ============================================================
# 15. TRAINING HISTORY ANALYSIS
# ============================================================

# For models with a regular single-stage history,
# we can examine training vs validation performance.
#
# EfficientNet has two stages, so we keep those
# stages separate in the history analysis.
#
# This diagnostic does not prove or disprove
# overfitting by itself because training metrics
# are measured during augmentation / dropout.

history_records = []

for model_name, history in histories.items():

    if (
        "accuracy" not in history.columns
        or "val_accuracy" not in history.columns
        or "val_loss" not in history.columns
    ):
        print(
            f"[WARNING] Incomplete history: {model_name}"
        )
        continue

    valid_history = history.dropna(
        subset=["val_loss"]
    ).copy()

    if valid_history.empty:
        continue

    if "stage" in valid_history.columns:

        # Analyze each EfficientNet stage separately.
        stages = list(
            valid_history["stage"].dropna().unique()
        )

    else:
        stages = ["single_stage"]

    for stage in stages:

        if stage == "single_stage":
            stage_data = valid_history.copy()
        else:
            stage_data = valid_history[
                valid_history["stage"] == stage
            ].copy()

        if stage_data.empty:
            continue

        best_index = stage_data[
            "val_loss"
        ].astype(float).idxmin()

        best_row = stage_data.loc[best_index]

        train_accuracy = to_float(
            best_row["accuracy"]
        ) * 100

        val_accuracy = to_float(
            best_row["val_accuracy"]
        ) * 100

        train_loss = (
            to_float(best_row["loss"])
            if "loss" in best_row.index
            else np.nan
        )

        val_loss = to_float(
            best_row["val_loss"]
        )

        history_records.append({
            "Model": model_name,
            "Stage": stage,
            "Best History Epoch": int(
                best_row["Epoch"]
            ),
            "Training Accuracy (%)": train_accuracy,
            "Validation Accuracy (%)": val_accuracy,
            "Train-Val Accuracy Gap (pp)": (
                train_accuracy - val_accuracy
            ),
            "Training Loss": train_loss,
            "Validation Loss": val_loss
        })

history_analysis = pd.DataFrame(
    history_records
)

history_analysis.to_csv(
    OUTPUT_DIR / "training_history_analysis.csv",
    index=False
)

# ============================================================
# 16. TRAINING VS VALIDATION CURVES
# ============================================================

for model_name, history in histories.items():

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    for metric in ["accuracy", "loss"]:

        val_metric = "val_" + metric

        if (
            metric not in history.columns
            or val_metric not in history.columns
        ):
            continue

        plt.figure(figsize=(11, 6))

        plt.plot(
            history["Epoch"],
            history[metric],
            label="Training"
        )

        plt.plot(
            history["Epoch"],
            history[val_metric],
            label="Validation"
        )

        if (
            "stage" in history.columns
            and history["stage"].nunique() > 1
        ):

            first_stage = history["stage"].iloc[0]

            stage1_rows = history[
                history["stage"] == first_stage
            ]

            if not stage1_rows.empty:

                boundary = (
                    stage1_rows["Epoch"].max() + 0.5
                )

                plt.axvline(
                    boundary,
                    linestyle="--",
                    color="gray",
                    label="Fine-Tuning Starts"
                )

        plt.title(
            f"{model_name} - Training vs Validation {metric}"
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric.title())

        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{safe_name}_{metric}.png",
            dpi=200
        )

        plt.close()

# ============================================================
# 17. IDENTIFY BEST PERFORMING MODEL
# ============================================================

best_accuracy_index = df[
    "Test Accuracy (%)"
].idxmax()

best_f1_index = df[
    "F1-Score (%)"
].idxmax()

lowest_parameters_index = df[
    "Parameters"
].idxmin()

best_accuracy_model = df.loc[
    best_accuracy_index, "Model"
]

best_accuracy = df.loc[
    best_accuracy_index,
    "Test Accuracy (%)"
]

best_f1_model = df.loc[
    best_f1_index, "Model"
]

best_f1 = df.loc[
    best_f1_index, "F1-Score (%)"
]

smallest_model = df.loc[
    lowest_parameters_index, "Model"
]

smallest_parameters = df.loc[
    lowest_parameters_index, "Parameters"
]

# ============================================================
# 18. GENERATE FINAL ENGLISH REPORT
# ============================================================

report_lines = []

report_lines.append(
    "SMART TRAFFIC SIGN RECOGNITION"
)

report_lines.append(
    "FINAL MODEL PERFORMANCE COMPARISON"
)

report_lines.append("=" * 65)

report_lines.append(
    "\n1. EXPERIMENT OVERVIEW\n"
)

report_lines.append(
    "Dataset: German Traffic Sign Recognition Benchmark"
)

report_lines.append(
    "Number of Classes: 43"
)

report_lines.append(
    "Evaluation: Group-Aware Training/Validation Split"
)

report_lines.append(
    "Models: Basic CNN, DF-CNN, DF-CNN Improved, "
    "EfficientNet-B0"
)

report_lines.append(
    "\n2. INDIVIDUAL MODEL RESULTS\n"
)

for _, row in df.iterrows():

    report_lines.append(
        f"\nMODEL: {row['Model']}"
    )

    report_lines.append("-" * 50)

    for column in [
        "Validation Accuracy (%)",
        "Test Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)",
        "Specificity (%)",
        "Top-3 Accuracy (%)"
    ]:

        report_lines.append(
            f"{column}: {format_percent(row[column])}"
        )

    report_lines.append(
        "Validation Loss: "
        + format_number(row["Validation Loss"], 4)
    )

    report_lines.append(
        "Test Loss: "
        + format_number(row["Test Loss"], 4)
    )

    report_lines.append(
        f"Parameters: {int(row['Parameters']):,}"
    )

    report_lines.append(
        "Training Time: "
        + format_number(row["Training Time (s)"])
        + " seconds"
    )

    report_lines.append(
        "Inference Time: "
        + format_number(row["Inference Time (s)"])
        + " seconds"
    )

    report_lines.append(
        "Absolute Validation-Test Gap: "
        + format_number(row["Absolute Gap (pp)"])
        + " percentage points"
    )

report_lines.append(
    "\n3. BEST OBSERVED RESULTS\n"
)

report_lines.append(
    f"Highest Test Accuracy: {best_accuracy_model}"
    f" ({best_accuracy:.2f}%)"
)

report_lines.append(
    f"Highest Macro F1-Score: {best_f1_model}"
    f" ({best_f1:.2f}%)"
)

report_lines.append(
    f"Fewest Parameters: {smallest_model}"
    f" ({int(smallest_parameters):,})"
)

report_lines.append(
    "\n4. GENERALIZATION ANALYSIS\n"
)

report_lines.append(
    "The validation-test accuracy gap measures the "
    "difference between two held-out datasets. "
    "It is not equivalent to the train-validation "
    "overfitting gap."
)

report_lines.append(
    "Training-history curves should also be inspected "
    "for divergence between training and validation "
    "performance."
)

report_lines.append(
    "Training accuracy can be affected by augmentation "
    "and dropout, so these gaps are diagnostic rather "
    "than definitive proof of overfitting."
)

if not history_analysis.empty:

    report_lines.append(
        "\nTraining-history diagnostics "
        "(best validation-loss epoch per stage):"
    )

    report_lines.append(
        history_analysis.to_string(index=False)
    )

report_lines.append(
    "\n5. EFFICIENCY ANALYSIS\n"
)

report_lines.append(
    "Parameter count measures model size but does "
    "not directly measure energy consumption."
)

report_lines.append(
    "Training and inference times depend on hardware, "
    "batch size, input resolution and execution setup. "
    "Timing comparisons must be interpreted with "
    "these differences in mind."
)

report_lines.append(
    "\n6. EVALUATION LIMITATIONS\n"
)

report_lines.append(
    "The known training-validation sequence overlap "
    "was removed using the group-aware split."
)

report_lines.append(
    "Zero shared groups and image paths do not "
    "exclude every possible form of data leakage."
)

report_lines.append(
    "Multiple model experiments were evaluated on "
    "the official test set. Repeated test inspection "
    "can introduce model-selection bias."
)

report_lines.append(
    "Results are observational comparisons of "
    "different architectures and training setups, "
    "not controlled ablation experiments."
)

report_lines.append(
    "\n7. CONCLUSION\n"
)

report_lines.append(
    f"The highest observed test accuracy was achieved "
    f"by {best_accuracy_model}, reaching "
    f"{best_accuracy:.2f}%."
)

report_lines.append(
    "The final discussion should consider both "
    "predictive performance and computational cost."
)

report_lines.append("=" * 65)

report = "\n".join(
    report_lines
)

report_path = OUTPUT_DIR / "final_report.txt"

report_path.write_text(
    report,
    encoding="utf-8"
)

# ============================================================
# 19. FINAL CONSOLE RESULTS
# ============================================================

print("\n" + "=" * 65)
print("FINAL RESULTS")
print("=" * 65)

print(
    "\nHighest Test Accuracy:",
    best_accuracy_model,
    f"({best_accuracy:.2f}%)"
)

print(
    "Highest Macro F1:",
    best_f1_model,
    f"({best_f1:.2f}%)"
)

print(
    "Smallest Model:",
    smallest_model,
    f"({int(smallest_parameters):,} parameters)"
)

print("\nGENERALIZATION GAPS:")

for _, row in df.iterrows():

    print(
        f"{row['Model']}: "
        f"{row['Absolute Gap (pp)']:.2f} pp"
    )

print("\n" + "=" * 65)
print("FINAL COMPARISON COMPLETED!")
print("=" * 65)

print("\nNo model was retrained.")
print("No epochs were executed.")

print("\nAll results saved to:")
print(OUTPUT_DIR)

print("\nGenerated:")
print("- all_models_comparison.csv")
print("- all_models_comparison.xlsx")
print("- training_history_analysis.csv")
print("- final_report.txt")
print("- Comparison charts")
print("- Training / Validation graphs")
