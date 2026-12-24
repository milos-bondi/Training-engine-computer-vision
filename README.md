# Training Engine & Computer Vision (CIFAR-10)

A modular, reproducible PyTorch training pipeline for CIFAR-10 image classification featuring YAML-based configuration, atomic checkpointing with full RNG resumption, unit testing, and systematic experiment tracking.

## Features

- **Reproducible Data Pipeline (`src/vision/data.py`)**: Deterministic train/val split via `torch.Generator`, optional data augmentation (`RandomCrop`, `RandomHorizontalFlip`) for training only, and per-epoch deterministic batch shuffling.
- **Custom CNN (`src/vision/model.py`)**: `SmallCNN` (3 `ConvBlock` layers with BatchNorm, ReLU, MaxPool, Global Average Pooling, and Dropout) — **94,762 trainable parameters**.
- **Training Engine (`src/vision/engine.py`)**: Decoupled `Trainer` supporting epoch/batch LR scheduling, live metrics tracking (`ClassificationMeter`: loss, accuracy, macro-F1, confusion matrix), and automatic `best.pt` / `last.pt` checkpointing.
- **Atomic Checkpointing & Resume (`src/vision/checkpoint.py`)**: Saves model, optimizer, scheduler, global epoch, best metric, and Python/NumPy/PyTorch RNG states via temp-file + `os.replace`. Handles corrupted checkpoints with readable errors.
- **CLI (`train.py`)**: Supports `--config`, `--resume`, and `--eval-only` (evaluating on the held-out test set and extracting the top-10 highest-confidence misclassifications).

## Project Structure

```text
├── configs/              # Experiment YAML configurations
├── src/vision/
│   ├── config.py         # Dataclass config loader & validation
│   ├── data.py           # CIFAR-10 datasets, transforms & DataLoaders
│   ├── model.py          # SmallCNN architecture & parameter counter
│   ├── metrics.py        # ClassificationMeter (accuracy, macro-F1, CM)
│   ├── checkpoint.py     # Atomic save_checkpoint & resume
│   └── engine.py         # Trainer loop
├── tests/
│   └── test_resume.py    # Resume equivalence & corruption tests
└── train.py              # CLI entry point (train, resume, eval-only)


Usage
Run Tests
Bash
uv run pytest -v
Train a Model
Bash
uv run python train.py --config configs/sgd.yaml
Resume Training from Checkpoint
Bash
uv run python train.py --config configs/sgd.yaml --resume results/sgd_seed42/checkpoints/last.pt
Evaluate Best Checkpoint on Test Set (Error Analysis)
Bash
uv run python train.py --config configs/sgd.yaml --resume results/sgd_seed42/checkpoints/best.pt --eval-only
Outputs are saved to cfg.output_dir:
resolved_config.yaml — exact configuration used
metrics.json — training/validation history, duration, parameter count
test_eval.json — test metrics, confusion matrix, and top-10 misclassified samples
checkpoints/last.pt and checkpoints/best.pt
Experiment Results
All experiments were run for 20 epochs on SmallCNN (94,762 parameters) with batch_size=128, num_workers=0, and CosineAnnealingLR.
1. Ablation Study
Experiment	Augment	Optimizer	LR	Best Val Acc	Best Val Macro-F1	Duration
baseline	No	AdamW (wd=1e-4)	0.001	75.24%	0.7503	36.77s
aug	Yes	AdamW (wd=1e-4)	0.001	73.96%	0.7360	37.66s
sgd	Yes	SGD (mom=0.9, wd=5e-4)	0.05	79.62%	0.7951	43.69s
Key takeaway: With 20 epochs and data augmentation enabled, AdamW (lr=1e-3) underfits (Train Acc: 70.44%, Val Acc: 73.96%). Switching to SGD with momentum (lr=0.05, momentum=0.9) combined with Cosine Annealing and augmentation improves validation Macro-F1 by +4.48 pts over the baseline.
2. Multi-Seed Stability (sgd config)
Run	Best Val Acc	Best Val Macro-F1	Duration
sgd.yaml (seed 42)	79.62%	0.7951	52.35s
sgd_seed7.yaml (seed 7)	77.30%	0.7711	54.23s
sgd_seed123.yaml (seed 123)	79.22%	0.7916	62.98s
Mean ± Std	78.71% ± 1.24%	0.7859 ± 0.0130	56.52s ± 5.67s
3. Final Test Set Evaluation (results/sgd_seed42/checkpoints/best.pt)
Test Accuracy: 78.57%
Test Macro-F1: 0.7854
Test Loss: 0.6226
The test metrics align closely with the multi-seed validation average (78.71% ± 1.24%), confirming strong generalization without overfitting.
Per-class insights (from confusion matrix):
Strongest classes: automobile (900/1000), ship (895/1000), truck (875/1000), airplane (816/1000), frog (809/1000), horse (806/1000).
Hardest classes: cat (624/1000), bird (679/1000), dog (716/1000).
Largest confusion pairs:
cat ↔ dog: 147 cat predicted as dog, 138 dog predicted as cat.
cat → bird (71) and cat → frog (65).
bird → deer (69) and bird → airplane (59).
airplane → ship (64) and ship → airplane (47).
automobile ↔ truck: 58 automobile predicted as truck, 55 truck predicted as automobile.
4. Error Analysis (Top-10 High-Confidence Misclassifications)
Index	True Label	Predicted Label	Confidence
3645	automobile	truck	99.83%
8521	truck	ship	99.67%
8981	horse	deer	99.64%
7559	ship	automobile	99.61%
1693	deer	ship	99.55%
9449	truck	automobile	99.46%
1686	airplane	ship	99.42%
6439	cat	deer	99.39%
802	deer	bird	99.28%
2405	cat	frog	99.24%
Observations:
Fine-grained semantic overlap: Several top errors involve visually similar classes at 32×32 resolution (automobile ↔ truck at #3645 and #9449, horse → deer at #8981).
Background/context shortcuts: Mistakes like airplane → ship (#1686), truck → ship (#8521), and deer → ship (#1693) suggest the shallow 3-block CNN occasionally relies heavily on uniform blue/gray backgrounds rather than object silhouette.
Overconfidence: High softmax confidence (>99.2%) on misclassified samples is typical for cross-entropy training without label smoothing or temperature scaling.