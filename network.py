"""A two-hidden-layer neural network implemented with NumPy only."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class NeuralNetwork:
    """Fully connected classifier with two ReLU hidden layers and softmax output.

    The default dimensions define the MNIST architecture used by ``train.py``:
    784 input features -> 128 hidden units -> 64 hidden units -> 10 classes.
    Smaller dimensions can be supplied for tests and hand-worked examples.
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden1_size: int = 128,
        hidden2_size: int = 64,
        output_size: int = 10,
        *,
        seed: int = 42,
        dtype: np.dtype = np.float32,
    ) -> None:
        sizes = (input_size, hidden1_size, hidden2_size, output_size)
        if any(size <= 0 for size in sizes):
            raise ValueError(f"All layer sizes must be positive; received {sizes}.")

        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.output_size = output_size
        self.dtype = np.dtype(dtype)

        rng = np.random.default_rng(seed)
        self.parameters = {
            # He initialization preserves variance through ReLU layers.
            "W1": (
                rng.standard_normal((input_size, hidden1_size))
                * np.sqrt(2.0 / input_size)
            ).astype(self.dtype),
            "b1": np.zeros((1, hidden1_size), dtype=self.dtype),
            "W2": (
                rng.standard_normal((hidden1_size, hidden2_size))
                * np.sqrt(2.0 / hidden1_size)
            ).astype(self.dtype),
            "b2": np.zeros((1, hidden2_size), dtype=self.dtype),
            # Xavier-style scaling suits the linear logits before softmax.
            "W3": (
                rng.standard_normal((hidden2_size, output_size))
                * np.sqrt(1.0 / hidden2_size)
            ).astype(self.dtype),
            "b3": np.zeros((1, output_size), dtype=self.dtype),
        }

    @staticmethod
    def _relu(values: np.ndarray) -> np.ndarray:
        return np.maximum(values, 0)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        # Subtracting each row's maximum prevents exp() overflow without
        # changing the probabilities: softmax(z) == softmax(z - constant).
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted_logits)
        return exponentials / np.sum(exponentials, axis=1, keepdims=True)

    def forward(
        self, inputs: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run the forward pass and return probabilities plus cached activations."""
        inputs = np.asarray(inputs, dtype=self.dtype)
        if inputs.ndim != 2 or inputs.shape[1] != self.input_size:
            raise ValueError(
                "inputs must have shape "
                f"(batch_size, {self.input_size}); received {inputs.shape}."
            )

        W1, b1 = self.parameters["W1"], self.parameters["b1"]
        W2, b2 = self.parameters["W2"], self.parameters["b2"]
        W3, b3 = self.parameters["W3"], self.parameters["b3"]

        Z1 = inputs @ W1 + b1
        A1 = self._relu(Z1)
        Z2 = A1 @ W2 + b2
        A2 = self._relu(Z2)
        Z3 = A2 @ W3 + b3
        probabilities = self._softmax(Z3)

        cache = {
            "X": inputs,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
            "Z3": Z3,
            "P": probabilities,
        }
        return probabilities, cache

    def loss(self, probabilities: np.ndarray, labels: np.ndarray) -> float:
        """Return mean categorical cross-entropy for integer class labels."""
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels)
        if probabilities.ndim != 2:
            raise ValueError("probabilities must be a two-dimensional array.")
        if labels.ndim != 1 or len(labels) != len(probabilities):
            raise ValueError(
                "labels must have shape (batch_size,) matching probabilities."
            )
        if np.any((labels < 0) | (labels >= probabilities.shape[1])):
            raise ValueError("labels contain a class index outside the output range.")

        correct_class_probabilities = probabilities[
            np.arange(len(labels)), labels.astype(np.intp)
        ]
        # Clipping makes log(0) impossible in finite-precision arithmetic.
        safe_probabilities = np.clip(
            correct_class_probabilities, np.finfo(probabilities.dtype).tiny, 1.0
        )
        return float(-np.mean(np.log(safe_probabilities)))

    def backward(
        self, labels: np.ndarray, cache: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Compute every parameter gradient manually using the chain rule."""
        labels = np.asarray(labels)
        probabilities = cache["P"]
        batch_size = len(labels)
        if labels.ndim != 1 or batch_size != len(probabilities):
            raise ValueError(
                "labels must have shape (batch_size,) matching the cached batch."
            )
        if batch_size == 0:
            raise ValueError("Cannot backpropagate through an empty batch.")
        if np.any((labels < 0) | (labels >= self.output_size)):
            raise ValueError("labels contain a class index outside the output range.")

        X, Z1, A1 = cache["X"], cache["Z1"], cache["A1"]
        Z2, A2 = cache["Z2"], cache["A2"]
        W2, W3 = self.parameters["W2"], self.parameters["W3"]

        # Combined softmax + cross-entropy derivative. The division accounts
        # for taking the mean loss over the batch.
        dZ3 = probabilities.copy()
        dZ3[np.arange(batch_size), labels.astype(np.intp)] -= 1.0
        dZ3 /= batch_size

        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        dA2 = dZ3 @ W3.T
        dZ2 = dA2 * (Z2 > 0)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (Z1 > 0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
        }

    def update(self, gradients: dict[str, np.ndarray], learning_rate: float) -> None:
        """Apply one mini-batch gradient-descent update."""
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        expected_names = set(self.parameters)
        if set(gradients) != expected_names:
            raise ValueError(
                f"Expected gradients for {sorted(expected_names)}; "
                f"received {sorted(gradients)}."
            )

        for name, parameter in self.parameters.items():
            gradient = gradients[name]
            if gradient.shape != parameter.shape:
                raise ValueError(
                    f"Gradient {name} has shape {gradient.shape}; "
                    f"expected {parameter.shape}."
                )
            parameter -= learning_rate * gradient

    def predict(self, inputs: np.ndarray, *, batch_size: int = 1024) -> np.ndarray:
        """Predict classes in chunks so evaluation does not require a huge cache."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        inputs = np.asarray(inputs)
        predictions = []
        for start in range(0, len(inputs), batch_size):
            probabilities, _ = self.forward(inputs[start : start + batch_size])
            predictions.append(np.argmax(probabilities, axis=1))
        if not predictions:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(predictions)

    def save(self, path: str | Path) -> None:
        """Save parameter arrays and architecture metadata in NumPy's NPZ format."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            **self.parameters,
            layer_sizes=np.array(
                [
                    self.input_size,
                    self.hidden1_size,
                    self.hidden2_size,
                    self.output_size,
                ],
                dtype=np.int64,
            ),
        )

