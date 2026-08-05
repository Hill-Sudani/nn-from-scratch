"""Checks for the standard-library IDX parser."""

from __future__ import annotations

import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mnist import read_idx_images, read_idx_labels


class MnistParserTests(unittest.TestCase):
    def test_reads_idx_images_and_labels(self) -> None:
        images = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        labels = np.array([7, 2], dtype=np.uint8)

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            image_path = directory / "images.gz"
            label_path = directory / "labels.gz"

            with gzip.open(image_path, "wb") as file:
                file.write(struct.pack(">IIII", 2051, 2, 3, 4))
                file.write(images.tobytes())
            with gzip.open(label_path, "wb") as file:
                file.write(struct.pack(">II", 2049, 2))
                file.write(labels.tobytes())

            np.testing.assert_array_equal(read_idx_images(image_path), images)
            np.testing.assert_array_equal(read_idx_labels(label_path), labels)

    def test_rejects_incorrect_magic_number(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bad-images.gz"
            with gzip.open(path, "wb") as file:
                file.write(struct.pack(">IIII", 1234, 1, 1, 1))
                file.write(b"\x00")

            with self.assertRaisesRegex(ValueError, "expected 2051"):
                read_idx_images(path)


if __name__ == "__main__":
    unittest.main()

