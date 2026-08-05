"""Download and parse the original MNIST IDX files without ML libraries."""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download_file(url: str, destination: Path) -> None:
    """Download to a temporary file and rename only after success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def download_mnist(data_dir: str | Path) -> dict[str, Path]:
    """Download missing MNIST gzip files and return all four local paths."""
    data_dir = Path(data_dir)
    paths = {name: data_dir / filename for name, filename in FILES.items()}
    for name, path in paths.items():
        if not path.exists():
            print(f"Downloading {FILES[name]}...")
            _download_file(f"{BASE_URL}/{FILES[name]}", path)
    return paths


def read_idx_images(path: str | Path) -> np.ndarray:
    """Read an IDX image gzip as an array with shape (examples, rows, columns)."""
    with gzip.open(path, "rb") as file:
        header = file.read(16)
        if len(header) != 16:
            raise ValueError(f"{path} has an incomplete IDX image header.")
        magic, count, rows, columns = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(f"{path} has image magic number {magic}; expected 2051.")
        raw_data = file.read()

    expected_bytes = count * rows * columns
    if len(raw_data) != expected_bytes:
        raise ValueError(
            f"{path} contains {len(raw_data)} image bytes; expected {expected_bytes}."
        )
    return np.frombuffer(raw_data, dtype=np.uint8).reshape(count, rows, columns)


def read_idx_labels(path: str | Path) -> np.ndarray:
    """Read an IDX label gzip as an array with shape (examples,)."""
    with gzip.open(path, "rb") as file:
        header = file.read(8)
        if len(header) != 8:
            raise ValueError(f"{path} has an incomplete IDX label header.")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"{path} has label magic number {magic}; expected 2049.")
        raw_data = file.read()

    if len(raw_data) != count:
        raise ValueError(
            f"{path} contains {len(raw_data)} labels; expected {count}."
        )
    return np.frombuffer(raw_data, dtype=np.uint8)


def load_mnist(
    data_dir: str | Path = "data",
    *,
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized, flattened train/test images and integer labels."""
    data_dir = Path(data_dir)
    paths = (
        download_mnist(data_dir)
        if download
        else {name: data_dir / filename for name, filename in FILES.items()}
    )
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "MNIST files are missing and downloading is disabled: "
            + ", ".join(missing)
        )

    train_images = read_idx_images(paths["train_images"])
    train_labels = read_idx_labels(paths["train_labels"])
    test_images = read_idx_images(paths["test_images"])
    test_labels = read_idx_labels(paths["test_labels"])

    if len(train_images) != len(train_labels):
        raise ValueError("Training image and label counts do not match.")
    if len(test_images) != len(test_labels):
        raise ValueError("Test image and label counts do not match.")
    if train_images.shape[1:] != (28, 28) or test_images.shape[1:] != (28, 28):
        raise ValueError("Expected MNIST images to be 28 by 28 pixels.")

    train_inputs = train_images.reshape(len(train_images), -1).astype(np.float32)
    test_inputs = test_images.reshape(len(test_images), -1).astype(np.float32)
    train_inputs /= 255.0
    test_inputs /= 255.0

    return train_inputs, train_labels, test_inputs, test_labels

