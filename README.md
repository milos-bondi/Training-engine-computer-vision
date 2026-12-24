# CIFAR-10 Training Engine

A compact PyTorch project for reproducible CIFAR-10 image classification. It includes configurable data loading, a small convolutional network, training and validation metrics, atomic checkpoints, resume support, and test-set error analysis.

## Features

- YAML-based experiment configuration with device selection and validation.
- Seeded train/validation split and deterministic epoch-level shuffling.
- Optional random crop and horizontal-flip augmentation for training data.
- `SmallCNN` with three convolutional blocks, batch normalization, pooling, global average pooling, and dropout (94,762 trainable parameters).
- Loss, accuracy, macro-F1, and confusion-matrix reporting.
- Atomic `last.pt` and `best.pt` checkpoints, including optimizer, scheduler, and random-number-generator state.
- Resume training and evaluate a checkpoint on the held-out CIFAR-10 test set.

## Repository layout

```text
configs/             Experiment configurations
scripts/             Utility scripts
src/vision/          Data, model, metrics, checkpoint, and training components
tests/               Unit and reproducibility tests
train.py             Command-line entry point
results/             Generated experiment outputs (not tracked)
```

## Setup

The project requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

Run the test suite:

```bash
uv run pytest -v
```

Train using a configuration:

```bash
uv run python train.py --config configs/baseline.yaml
```

Resume from a checkpoint:

```bash
uv run python train.py --config configs/sgd.yaml --resume results/sgd_seed42/checkpoints/last.pt
```

Evaluate a checkpoint on the test set and list the highest-confidence errors:

```bash
uv run python train.py --config configs/sgd.yaml --resume results/sgd_seed42/checkpoints/best.pt --eval-only
```

The output directory configured in each YAML file receives `resolved_config.yaml`, `metrics.json`, `test_eval.json` (for evaluation), and a `checkpoints/` directory when training with checkpointing enabled. CIFAR-10 is downloaded automatically when needed.

## Experiment results

The results below are the values recorded for the runs included with this repository. Each run used 20 epochs, `SmallCNN` (94,762 trainable parameters), and a batch size of 128. The recorded runs used cosine learning-rate scheduling.

### Configuration comparison

| Run | Augmentation | Optimizer (configured) | Learning rate | Best validation accuracy | Best validation macro-F1 | Duration |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Baseline | No | AdamW, weight decay 1e-4 | 0.001 | 75.24% | 0.7503 | 36.77 s |
| Augmented | Yes | AdamW, weight decay 1e-4 | 0.001 | 73.96% | 0.7360 | 37.66 s |
| `sgd.yaml` | Yes | **AdamW**, weight decay 5e-4 | 0.05 | 79.62% | 0.7951 | 43.69 s |

The `sgd*.yaml` files currently specify `optimizer: "adamw"`, despite their names and the original experiment notes describing SGD. The table reflects the checked-in configuration; the reported metrics should not be attributed to SGD without confirming which optimizer produced those runs.

### Seed stability (`sgd` configurations)

| Configuration | Seed | Best validation accuracy | Best validation macro-F1 | Duration |
| --- | ---: | ---: | ---: | ---: |
| `sgd.yaml` | 42 | 79.62% | 0.7951 | 52.35 s |
| `sgd_seed7.yaml` | 7 | 77.30% | 0.7711 | 54.23 s |
| `sgd_seed123.yaml` | 123 | 79.22% | 0.7916 | 62.98 s |
| Mean ± standard deviation | — | 78.71% ± 1.24% | 0.7859 ± 0.0130 | 56.52 s ± 5.67 s |

### Test-set evaluation

Recorded evaluation of `results/sgd_seed42/checkpoints/best.pt`:

| Metric | Result |
| --- | ---: |
| Accuracy | 78.57% |
| Macro-F1 | 0.7854 |
| Loss | 0.6226 |

Per-class correct predictions from the 1,000 test examples per class:

- Strongest: automobile (900), ship (895), truck (875), airplane (816), frog (809), and horse (806).
- Most challenging: cat (624), bird (679), and dog (716).

Notable confusion pairs include cat/dog (147 cats predicted as dogs; 138 dogs predicted as cats), automobile/truck (58 automobiles predicted as trucks; 55 trucks predicted as automobiles), and airplane/ship (64 airplanes predicted as ships; 47 ships predicted as airplanes).

### Highest-confidence misclassifications

| Test index | True class | Predicted class | Confidence |
| ---: | --- | --- | ---: |
| 3645 | automobile | truck | 99.83% |
| 8521 | truck | ship | 99.67% |
| 8981 | horse | deer | 99.64% |
| 7559 | ship | automobile | 99.61% |
| 1693 | deer | ship | 99.55% |
| 9449 | truck | automobile | 99.46% |
| 1686 | airplane | ship | 99.42% |
| 6439 | cat | deer | 99.39% |
| 802 | deer | bird | 99.28% |
| 2405 | cat | frog | 99.24% |

These examples show class overlap at CIFAR-10's 32×32 resolution and high-confidence mistakes. The table is descriptive of this run and does not establish why individual errors occurred.
