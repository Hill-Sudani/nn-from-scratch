"""Metrics and plots for the NumPy MNIST classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _pyplot():
    """Load Matplotlib with a file-only backend that works without a GUI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def classification_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    *,
    number_of_classes: int = 10,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return overall accuracy, confusion matrix, and per-class accuracy."""
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)
    if true_labels.ndim != 1 or predicted_labels.ndim != 1:
        raise ValueError("true_labels and predicted_labels must be one-dimensional.")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have equal length.")
    if len(true_labels) == 0:
        raise ValueError("Cannot evaluate an empty set of labels.")
    if number_of_classes <= 0:
        raise ValueError("number_of_classes must be positive.")
    if np.any((true_labels < 0) | (true_labels >= number_of_classes)):
        raise ValueError("true_labels contain an out-of-range class.")
    if np.any((predicted_labels < 0) | (predicted_labels >= number_of_classes)):
        raise ValueError("predicted_labels contain an out-of-range class.")

    confusion_matrix = np.zeros(
        (number_of_classes, number_of_classes), dtype=np.int64
    )
    np.add.at(
        confusion_matrix,
        (true_labels.astype(np.intp), predicted_labels.astype(np.intp)),
        1,
    )

    class_totals = confusion_matrix.sum(axis=1)
    per_class_accuracy = np.divide(
        np.diag(confusion_matrix),
        class_totals,
        out=np.full(number_of_classes, np.nan, dtype=np.float64),
        where=class_totals != 0,
    )
    overall_accuracy = float(np.mean(true_labels == predicted_labels))
    return overall_accuracy, confusion_matrix, per_class_accuracy


def plot_training_curves(history: dict[str, list[float]], path: str | Path) -> None:
    """Save loss and accuracy across epochs as a single two-panel figure."""
    plt = _pyplot()

    epochs = np.arange(1, len(history["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["loss"], marker="o", color="tab:blue")
    axes[0].set_title("Training cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean loss")
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["accuracy"], marker="o", color="tab:green")
    axes[1].set_title("Training accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)

    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_confusion_matrix(matrix: np.ndarray, path: str | Path) -> None:
    """Save a labeled confusion-matrix heatmap."""
    plt = _pyplot()

    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be a square two-dimensional array.")

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    classes = np.arange(matrix.shape[0])
    axis.set(
        xticks=classes,
        yticks=classes,
        xlabel="Predicted digit",
        ylabel="True digit",
        title="MNIST test-set confusion matrix",
    )

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=8,
            )

    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
