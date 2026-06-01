import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless execution
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

from services.data_prep import CLASS_NAMES


def print_classification_report(y_true, y_pred, class_names=None):
    if class_names is None:
        class_names = CLASS_NAMES

    report_str = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    print("CLASSIFICATION REPORT")
    print(report_str)
    print(f"Overall Accuracy   : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Balanced Accuracy  : {balanced_accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro F1           : {f1_score(y_true, y_pred, average='macro'):.4f}")

    return report_dict


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path=None):
    if class_names is None:
        class_names = CLASS_NAMES

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix – Driving Event Detector", fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    plt.close(fig)


def compute_avg_confidence(y_proba, class_names=None):
    if class_names is None:
        class_names = CLASS_NAMES

    predicted_classes = np.argmax(y_proba, axis=1)
    max_confidences = np.max(y_proba, axis=1)

    records = []
    for idx, name in enumerate(class_names):
        mask = predicted_classes == idx
        if mask.sum() > 0:
            avg_conf = max_confidences[mask].mean()
            count = mask.sum()
        else:
            avg_conf = 0.0
            count = 0
        records.append(
            {"Class": name, "Avg Confidence": f"{avg_conf:.4f}", "Count": count}
        )

    confidence_df = pd.DataFrame(records)

    print("AVERAGE CONFIDENCE SCORES PER CLASS")
    print(confidence_df.to_string(index=False))

    return confidence_df


def plot_sample_confidences(y_proba, n_samples=8, class_names=None, save_path=None):
    if class_names is None:
        class_names = CLASS_NAMES

    n_samples = min(n_samples, len(y_proba))
    rng = np.random.default_rng(42)
    indices = rng.choice(len(y_proba), size=n_samples, replace=False)
    indices.sort()

    cols = min(4, n_samples)
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.atleast_2d(axes)

    colors = ["#4CAF50", "#F44336", "#2196F3", "#FF9800"]

    for i, idx in enumerate(indices):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        probs = y_proba[idx]
        bars = ax.bar(class_names, probs, color=colors, edgecolor="white")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Window #{idx}", fontsize=10, fontweight="bold")
        ax.set_ylabel("Probability")

        for bar, p in zip(bars, probs):
            if p > 0.02:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{p:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.tick_params(axis="x", labelsize=8, rotation=25)

    for i in range(n_samples, rows * cols):
        r, c = divmod(i, cols)
        axes[r][c].set_visible(False)

    fig.suptitle(
        "Per-Class Confidence Scores – Sample Windows",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def full_evaluation(y_true, y_pred, y_proba=None, class_names=None, output_dir=None):
    import os

    if class_names is None:
        class_names = CLASS_NAMES

    save_cm = None
    save_conf = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_cm = os.path.join(output_dir, "confusion_matrix.png")
        save_conf = os.path.join(output_dir, "sample_confidences.png")

    report = print_classification_report(y_true, y_pred, class_names)

    plot_confusion_matrix(y_true, y_pred, class_names, save_path=save_cm)

    if y_proba is not None:
        compute_avg_confidence(y_proba, class_names)
        plot_sample_confidences(y_proba, n_samples=8, class_names=class_names, save_path=save_conf)

    return report
