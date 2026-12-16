from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from vision.checkpoint import resume
from vision.engine import Trainer
from vision.model import SmallCNN


def _build_deterministic_components(
    x: torch.Tensor,
    y: torch.Tensor,
    seed: int = 7,
    epochs: int = 2,
    checkpoint_dir: Path | None = None,
) -> tuple[Trainer, DataLoader, DataLoader]:
    torch.manual_seed(seed)
    dataset = TensorDataset(x, y)
    shuffle_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        dataset, batch_size=8, shuffle=True, generator=shuffle_gen, num_workers=0
    )
    val_loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    model = SmallCNN(num_classes=4, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
        num_classes=4,
        scheduler=scheduler,
        scheduler_step_on="epoch",
        checkpoint_dir=checkpoint_dir,
        seed=seed,
    )
    return trainer, train_loader, val_loader


def test_resume_equivalence_two_epochs_vs_one_plus_one(tmp_path: Path) -> None:
    torch.manual_seed(123)
    x = torch.randn(32, 3, 32, 32)
    y = torch.randint(0, 4, (32,))

    # 1. Run continuo: 2 epoche consecutive
    trainer_cont, train_a, val_a = _build_deterministic_components(
        x, y, seed=7, epochs=2, checkpoint_dir=None
    )
    hist_cont = trainer_cont.fit(train_a, val_a, epochs=2)

    # 2. Run interrotto e ripreso: 1 epoca -> save -> resume -> 1 epoca
    ckpt_dir = tmp_path / "checkpoints"
    trainer_part1, train_b1, val_b1 = _build_deterministic_components(
        x, y, seed=7, epochs=2, checkpoint_dir=ckpt_dir
    )
    hist_part1 = trainer_part1.fit(train_b1, val_b1, epochs=1)
    assert len(hist_part1) == 1

    # Nuovo trainer pulito che riparte dal checkpoint salvato all'epoca 1
    trainer_part2, train_b2, val_b2 = _build_deterministic_components(
        x, y, seed=7, epochs=2, checkpoint_dir=ckpt_dir
    )
    resume(ckpt_dir / "last.pt", trainer_part2)
    assert trainer_part2.start_epoch == 1

    hist_part2 = trainer_part2.fit(train_b2, val_b2, epochs=2)
    assert len(hist_part2) == 1

    # Confronto parametri del modello
    state_cont = trainer_cont.model.state_dict()
    state_resumed = trainer_part2.model.state_dict()
    assert state_cont.keys() == state_resumed.keys()
    for name in state_cont:
        assert torch.allclose(state_cont[name], state_resumed[name], atol=1e-5), (
            f"Mismatch sul parametro {name}"
        )

    # Confronto learning rate finale
    lr_cont = trainer_cont.optimizer.param_groups[0]["lr"]
    lr_resumed = trainer_part2.optimizer.param_groups[0]["lr"]
    assert abs(lr_cont - lr_resumed) < 1e-8

    # Confronto metriche della seconda epoca
    assert (
        abs(
            float(hist_cont[1]["train"]["loss"]) - float(hist_part2[0]["train"]["loss"])
        )
        < 1e-5
    )
    assert (
        abs(
            float(hist_cont[1]["val"]["macro_f1"])
            - float(hist_part2[0]["val"]["macro_f1"])
        )
        < 1e-5
    )


def test_corrupted_checkpoint_raises_readable_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"questo non e un file pytorch valido")

    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 4, (8,))
    trainer, _, _ = _build_deterministic_components(x, y)

    with pytest.raises(RuntimeError, match="corrotto"):
        resume(corrupt_path, trainer)
