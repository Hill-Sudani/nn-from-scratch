"""Train and evaluate the NumPy-only neural network on MNIST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation import (
    classification_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)
from mnist import load_mnist
from network import NeuralNetwork


def train(
    network: NeuralNetwork,
    inputs: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, list[float]]:
    """Run shuffled mini-batch gradient descent and collect epoch metrics."""
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if len(inputs) != len(labels) or len(inputs) == 0:
        raise ValueError("inputs and labels must have the same non-zero length.")

    rng = np.random.default_rng(seed)
    history: dict[str, list[float]] = {"loss": [], "accuracy": []}

    for epoch in range(1, epochs + 1):
        shuffled_indices = rng.permutation(len(inputs))
        total_loss = 0.0
        correct_predictions = 0

        for start in range(0, len(inputs), batch_size):
            batch_indices = shuffled_indices[start : start + batch_size]
            batch_inputs = inputs[batch_indices]
            batch_labels = labels[batch_indices]

            probabilities, cache = network.forward(batch_inputs)
            batch_loss = network.loss(probabilities, batch_labels)
            gradients = network.backward(batch_labels, cache)
            network.update(gradients, learning_rate)

            total_loss += batch_loss * len(batch_inputs)
            correct_predictions += int(
                np.sum(np.argmax(probabilities, axis=1) == batch_labels)
            )

        epoch_loss = total_loss / len(inputs)
        epoch_accuracy = correct_predictions / len(inputs)
        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_accuracy)
        print(
            f"Epoch {epoch:>2}/{epochs}: "
            f"loss={epoch_loss:.4f}, accuracy={epoch_accuracy:.2%}"
        )

    return history


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a two-hidden-layer NumPy network on MNIST."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Use only this many training examples (for a quick smoke run).",
    )
    parser.add_argument(
        "--limit-test",
        type=int,
        default=None,
        help="Use only this many test examples (for a quick smoke run).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading missing MNIST files.",
    )
    return parser.parse_args()


def _validate_limit(name: str, value: int | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be positive when supplied.")


def main() -> None:
    args = parse_arguments()
    _validate_limit("--limit-train", args.limit_train)
    _validate_limit("--limit-test", args.limit_test)

    train_inputs, train_labels, test_inputs, test_labels = load_mnist(
        args.data_dir, download=not args.no_download
    )
    if args.limit_train is not None:
        train_inputs = train_inputs[: args.limit_train]
        train_labels = train_labels[: args.limit_train]
    if args.limit_test is not None:
        test_inputs = test_inputs[: args.limit_test]
        test_labels = test_labels[: args.limit_test]

    print(
        f"Loaded {len(train_inputs):,} training and {len(test_inputs):,} "
        "test examples."
    )
    network = NeuralNetwork(seed=args.seed)
    history = train(
        network,
        train_inputs,
        train_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )

    predictions = network.predict(test_inputs)
    overall_accuracy, confusion_matrix, per_class_accuracy = (
        classification_metrics(test_labels, predictions)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    network.save(args.output_dir / "model.npz")
    plot_training_curves(history, args.output_dir / "training_curves.png")
    plot_confusion_matrix(
        confusion_matrix, args.output_dir / "confusion_matrix.png"
    )

    metrics = {
        "architecture": [784, 128, 64, 10],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "training_examples": len(train_inputs),
        "test_examples": len(test_inputs),
        "training_history": history,
        "test_accuracy": overall_accuracy,
        "per_class_accuracy": {
            str(digit): float(accuracy)
            for digit, accuracy in enumerate(per_class_accuracy)
        },
        "confusion_matrix": confusion_matrix.tolist(),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(f"\nTest accuracy: {overall_accuracy:.2%}")
    print("Per-class accuracy:")
    for digit, accuracy in enumerate(per_class_accuracy):
        print(f"  {digit}: {accuracy:.2%}")
    print(f"\nSaved model, metrics, and plots to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

