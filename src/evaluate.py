"""
Evaluation: Generate metrics, plots, and performance analysis.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc
)
import tensorflow as tf
from src.config import MODEL_PATH, HISTORY_PATH, OUTPUTS_DIR, EXTRACTED_FRAMES_DIR
from src.data_loader import create_data_generators


def plot_training_history(history=None):
    """Plot training and validation accuracy/loss curves."""
    if history is None:
        if not os.path.exists(HISTORY_PATH):
            print("[WARNING] No training history found.")
            return
        with open(HISTORY_PATH, "r") as f:
            history = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0d1117')

    epochs = range(1, len(history["accuracy"]) + 1)

    # --- Accuracy ---
    ax1.set_facecolor('#161b22')
    ax1.plot(epochs, history["accuracy"], color="#58a6ff", linewidth=2, label="Training Accuracy")
    ax1.plot(epochs, history["val_accuracy"], color="#f0883e", linewidth=2, label="Validation Accuracy")
    ax1.set_title("Model Accuracy", color="white", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", color="white")
    ax1.set_ylabel("Accuracy", color="white")
    ax1.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="white")
    ax1.tick_params(colors="white")
    ax1.grid(True, alpha=0.2, color="white")
    for spine in ax1.spines.values():
        spine.set_color("#30363d")

    # --- Loss ---
    ax2.set_facecolor('#161b22')
    ax2.plot(epochs, history["loss"], color="#58a6ff", linewidth=2, label="Training Loss")
    ax2.plot(epochs, history["val_loss"], color="#f0883e", linewidth=2, label="Validation Loss")
    ax2.set_title("Model Loss", color="white", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch", color="white")
    ax2.set_ylabel("Loss", color="white")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="white")
    ax2.tick_params(colors="white")
    ax2.grid(True, alpha=0.2, color="white")
    for spine in ax2.spines.values():
        spine.set_color("#30363d")

    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"  Training curves saved: {path}")
    return path


def plot_confusion_matrix(y_true, y_pred):
    """Plot a styled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="YlOrRd",
        xticklabels=["Alert", "Drowsy"],
        yticklabels=["Alert", "Drowsy"],
        ax=ax, annot_kws={"size": 18, "weight": "bold"},
        linewidths=2, linecolor="#30363d"
    )

    ax.set_title("Confusion Matrix", color="white", fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Predicted", color="white", fontsize=13)
    ax.set_ylabel("Actual", color="white", fontsize=13)
    ax.tick_params(colors="white", labelsize=12)

    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"  Confusion matrix saved: {path}")
    return path


def plot_roc_curve(y_true, y_scores):
    """Plot ROC curve with AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    ax.plot(fpr, tpr, color="#58a6ff", linewidth=2.5,
            label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#8b949e", linestyle="--", linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.1, color="#58a6ff")

    ax.set_title("ROC Curve", color="white", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.2, color="white")
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"  ROC curve saved: {path}")
    return roc_auc


def evaluate():
    """
    Full evaluation pipeline: load model, predict on validation data,
    generate all metrics and plots.
    """
    print("=" * 60)
    print("  Model Evaluation")
    print("=" * 60)

    # Load model
    if not os.path.exists(MODEL_PATH):
        print("[ERROR] No trained model found. Run train.py first.")
        return

    print("\n[1/5] Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load validation data
    print("[2/5] Loading validation data...")
    _, val_gen, _ = create_data_generators()

    # Predict
    print("[3/5] Generating predictions...")
    val_gen.reset()
    y_scores = model.predict(val_gen, verbose=1).flatten()
    y_pred = (y_scores > 0.5).astype(int)
    y_true = val_gen.classes[:len(y_pred)]

    # --- Training curves ---
    print("\n[4/5] Generating plots...")
    plot_training_history()

    # --- Confusion matrix ---
    plot_confusion_matrix(y_true, y_pred)

    # --- ROC curve ---
    roc_auc = plot_roc_curve(y_true, y_scores)

    # --- Classification report ---
    print("\n[5/5] Classification Report:")
    report = classification_report(
        y_true, y_pred,
        target_names=["Alert", "Drowsy"],
        output_dict=True
    )
    report_str = classification_report(
        y_true, y_pred,
        target_names=["Alert", "Drowsy"]
    )
    print(report_str)

    # Save report
    report["roc_auc"] = roc_auc
    report_path = os.path.join(OUTPUTS_DIR, "classification_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"  Report saved: {report_path}")

    # Summary
    print(f"\n{'='*60}")
    print(f"  Evaluation Summary")
    print(f"{'='*60}")
    print(f"  Accuracy:  {report['accuracy']:.4f}")
    print(f"  Precision: {report['weighted avg']['precision']:.4f}")
    print(f"  Recall:    {report['weighted avg']['recall']:.4f}")
    print(f"  F1 Score:  {report['weighted avg']['f1-score']:.4f}")
    print(f"  ROC AUC:   {roc_auc:.4f}")

    return report


if __name__ == "__main__":
    evaluate()
