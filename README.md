# Neural Network from Scratch (NumPy + MNIST)

This project trains a fully connected neural network on the original MNIST
handwritten-digit dataset without PyTorch, TensorFlow, Keras, autograd, or an
ML training library. NumPy supplies arrays and matrix multiplication; the
forward pass, cross-entropy loss, backpropagation, mini-batch gradient descent,
metrics, and IDX data parsing are implemented directly in this repository.

The concrete network is:

```text
784 input pixels -> 128 ReLU units -> 64 ReLU units -> 10 softmax probabilities
```

The detailed mathematical companion is [ARCHITECTURE.md](ARCHITECTURE.md). It
derives every gradient for this exact network, explains the design choices,
compares the implementation with autograd, and includes interview questions
with model answers.

## Project map

| File | Purpose |
| --- | --- |
| `network.py` | Explicit forward pass, cross-entropy loss, manual backpropagation, SGD update, prediction, and model saving |
| `mnist.py` | Standard-library download and parsing of the original gzip-compressed IDX files |
| `train.py` | Shuffled mini-batch training loop, CLI, final evaluation, and artifact creation |
| `evaluation.py` | Confusion matrix, per-class accuracy, training plots, and confusion-matrix plot |
| `tests/test_network.py` | Numerical gradient check plus forward, learning, softmax, and metric tests |
| `tests/test_mnist.py` | IDX parsing and validation tests |
| `ARCHITECTURE.md` | Full mathematical derivation and review guide |

## Setup

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

NumPy is the only numerical-computing dependency. Matplotlib is used only to
write the two requested plots.

## Train on MNIST

```powershell
python train.py
```

On the first run, `mnist.py` downloads the four original MNIST IDX gzip files
to `data/`. The default run uses all 60,000 training images, all 10,000 test
images, 10 epochs, batches of 128, and a learning rate of 0.05.

For a fast end-to-end smoke run:

```powershell
python train.py --epochs 1 --limit-train 2000 --limit-test 500
```

Useful options:

```text
--epochs N
--batch-size N
--learning-rate FLOAT
--seed N
--data-dir PATH
--output-dir PATH
--limit-train N
--limit-test N
--no-download
```

`--limit-train` takes the first `N` examples, so it is intended for plumbing
checks rather than representative accuracy measurements. Use the full dataset
for the final result.

## Verified default result

The default seeded configuration was run end to end on all 60,000 training
examples and all 10,000 test examples:

| Measurement | Observed value |
| --- | ---: |
| Epoch 1 training loss | 0.5823 |
| Epoch 10 training loss | 0.0976 |
| Epoch 1 online training accuracy | 83.94% |
| Epoch 10 online training accuracy | 97.22% |
| Final test accuracy | **97.01%** |
| Lowest per-class test accuracy | 95.24% (digit 9) |
| Highest per-class test accuracy | 98.88% (digit 0) |

These values are a reproducibility reference for seed 42, not a guaranteed
result across every NumPy/BLAS version or machine.

## Generated artifacts

Training writes these files under `artifacts/`:

| Artifact | Contents |
| --- | --- |
| `model.npz` | All six learned parameter arrays and the four layer sizes |
| `metrics.json` | Hyperparameters, epoch history, overall test accuracy, per-class accuracy, and raw confusion matrix |
| `training_curves.png` | Training cross-entropy loss and accuracy by epoch |
| `confusion_matrix.png` | Test-set confusion matrix with true digits on rows and predictions on columns |

The terminal also prints every epoch's loss and accuracy, followed by overall
and per-class test accuracy.

## Run the checks

```powershell
python -m unittest discover -s tests -v
```

The key check is not merely "training runs." The test suite perturbs every
weight and bias in a tiny network and estimates each derivative from:

```text
(loss(theta + epsilon) - loss(theta - epsilon)) / (2 * epsilon)
```

It then compares those numerical derivatives with the gradients returned by
the manual backpropagation code. This is slow for a production-sized network
but strong evidence for the chain-rule implementation on an equivalent small
architecture.

## Suggested reading order

1. Read the forward-pass section of `ARCHITECTURE.md`.
2. Trace `NeuralNetwork.forward` in `network.py`, checking each stated shape.
3. Work through the softmax/cross-entropy derivative.
4. Trace `NeuralNetwork.backward` from `dZ3` back to `dW1` and `db1`.
5. Read the training loop in `train.py`.
6. Run the tests and inspect the finite-difference check.
7. Train on MNIST and inspect both plots and `metrics.json`.

Do not treat a passing test suite as a substitute for understanding the
derivation. The manual review checklist at the end of `ARCHITECTURE.md` is
designed for an independent audit.
