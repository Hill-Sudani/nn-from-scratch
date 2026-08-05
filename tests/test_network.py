"""Independent checks for the forward pass, backpropagation, and metrics."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation import (
    classification_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)
from network import NeuralNetwork
from train import train


class NeuralNetworkTests(unittest.TestCase):
    def test_forward_shapes_and_probability_rows(self) -> None:
        network = NeuralNetwork(4, 5, 3, 2, seed=7, dtype=np.float64)
        inputs = np.array(
            [[1.0, -2.0, 0.5, 3.0], [-1.0, 0.0, 2.0, 1.0]],
            dtype=np.float64,
        )

        probabilities, cache = network.forward(inputs)

        self.assertEqual(probabilities.shape, (2, 2))
        self.assertEqual(cache["Z1"].shape, (2, 5))
        self.assertEqual(cache["A1"].shape, (2, 5))
        self.assertEqual(cache["Z2"].shape, (2, 3))
        self.assertEqual(cache["A2"].shape, (2, 3))
        self.assertEqual(cache["Z3"].shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))

    def test_softmax_is_stable_for_large_logits(self) -> None:
        logits = np.array(
            [[10_000.0, 10_001.0, 9_999.0], [-10_000.0, -9_999.0, -10_001.0]]
        )
        probabilities = NeuralNetwork._softmax(logits)

        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)

    def test_backpropagation_matches_finite_differences(self) -> None:
        """Check every gradient against the definition dL/dtheta."""
        rng = np.random.default_rng(11)
        inputs = rng.normal(size=(4, 4))
        labels = np.array([0, 1, 2, 1])
        network = NeuralNetwork(4, 3, 3, 3, seed=5, dtype=np.float64)

        probabilities, cache = network.forward(inputs)
        analytical_gradients = network.backward(labels, cache)
        epsilon = 1e-5

        for name, parameter in network.parameters.items():
            numerical_gradient = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                original_value = parameter[index]

                parameter[index] = original_value + epsilon
                plus_probabilities, _ = network.forward(inputs)
                plus_loss = network.loss(plus_probabilities, labels)

                parameter[index] = original_value - epsilon
                minus_probabilities, _ = network.forward(inputs)
                minus_loss = network.loss(minus_probabilities, labels)

                parameter[index] = original_value
                numerical_gradient[index] = (
                    plus_loss - minus_loss
                ) / (2.0 * epsilon)

            np.testing.assert_allclose(
                analytical_gradients[name],
                numerical_gradient,
                rtol=2e-4,
                atol=2e-6,
                err_msg=f"Gradient check failed for {name}",
            )

    def test_training_reduces_loss_on_a_learnable_tiny_problem(self) -> None:
        rng = np.random.default_rng(3)
        inputs = rng.normal(size=(120, 4))
        labels = (inputs[:, 0] + inputs[:, 1] > 0).astype(np.uint8)
        network = NeuralNetwork(4, 8, 6, 2, seed=9, dtype=np.float64)
        initial_probabilities, _ = network.forward(inputs)
        initial_loss = network.loss(initial_probabilities, labels)

        with contextlib.redirect_stdout(io.StringIO()):
            history = train(
                network,
                inputs,
                labels,
                epochs=30,
                batch_size=20,
                learning_rate=0.1,
                seed=13,
            )

        final_probabilities, _ = network.forward(inputs)
        final_loss = network.loss(final_probabilities, labels)
        final_accuracy = np.mean(np.argmax(final_probabilities, axis=1) == labels)
        self.assertLess(final_loss, initial_loss * 0.5)
        self.assertGreater(final_accuracy, 0.9)
        self.assertEqual(len(history["loss"]), 30)
        self.assertEqual(len(history["accuracy"]), 30)

    def test_saved_model_contains_all_parameters_and_layer_sizes(self) -> None:
        network = NeuralNetwork(4, 5, 3, 2, seed=7)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "model.npz"
            network.save(path)

            with np.load(path) as saved:
                self.assertEqual(
                    set(saved.files),
                    {"W1", "b1", "W2", "b2", "W3", "b3", "layer_sizes"},
                )
                np.testing.assert_array_equal(saved["layer_sizes"], [4, 5, 3, 2])
                for name, parameter in network.parameters.items():
                    np.testing.assert_array_equal(saved[name], parameter)


class ClassificationMetricsTests(unittest.TestCase):
    def test_confusion_matrix_orientation_and_per_class_accuracy(self) -> None:
        true_labels = np.array([0, 0, 1, 1, 1, 2])
        predicted_labels = np.array([0, 1, 1, 2, 1, 2])

        overall, matrix, per_class = classification_metrics(
            true_labels, predicted_labels, number_of_classes=3
        )

        expected_matrix = np.array([[1, 1, 0], [0, 2, 1], [0, 0, 1]])
        np.testing.assert_array_equal(matrix, expected_matrix)
        np.testing.assert_allclose(per_class, [0.5, 2.0 / 3.0, 1.0])
        self.assertAlmostEqual(overall, 4.0 / 6.0)

    def test_plot_functions_write_nonempty_png_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            curves_path = directory / "curves.png"
            matrix_path = directory / "matrix.png"

            plot_training_curves(
                {"loss": [1.2, 0.7], "accuracy": [0.5, 0.8]},
                curves_path,
            )
            plot_confusion_matrix(np.array([[8, 2], [1, 9]]), matrix_path)

            self.assertGreater(curves_path.stat().st_size, 1_000)
            self.assertGreater(matrix_path.stat().st_size, 1_000)


if __name__ == "__main__":
    unittest.main()
