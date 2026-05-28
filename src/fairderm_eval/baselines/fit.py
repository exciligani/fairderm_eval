from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from ..runtime.config import TrainConfig
from ..runtime.io import atomic_write_bytes
from ..runtime.seeding import set_seed

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class TrainState:
    backbone: str
    seed: int
    epochs_run: int
    best_val_loss: float
    history: list[float] = field(default_factory=list)


def _run_epoch(
    model: nn.Module,
    batches: Sequence[Batch],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    use_amp: bool,
) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    for inputs, targets in batches:
        inputs = inputs.to(device)
        targets = targets.to(device)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)
            if training and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total += float(loss.detach()) * inputs.shape[0]
        count += inputs.shape[0]
    return total / max(count, 1)


def fit(
    model: nn.Module,
    train_batches: Sequence[Batch],
    config: TrainConfig,
    val_batches: Sequence[Batch] | None = None,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> TrainState:
    set_seed(config.seed)
    device = device if device is not None else torch.device("cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    use_amp = config.amp and device.type == "cuda"
    history: list[float] = []
    best = float("inf")
    bad_epochs = 0
    epochs_run = 0
    for _ in range(config.epochs):
        train_loss = _run_epoch(model, train_batches, criterion, optimizer, device, use_amp)
        history.append(train_loss)
        epochs_run += 1
        eval_batches = val_batches if val_batches is not None else train_batches
        val_loss = _run_epoch(model, eval_batches, criterion, None, device, use_amp)
        if val_loss + 1e-6 < best:
            best = val_loss
            bad_epochs = 0
            if checkpoint_path is not None:
                _save(model, config, best, checkpoint_path)
        else:
            bad_epochs += 1
            if bad_epochs >= config.early_stopping_patience:
                break
    return TrainState(
        backbone=config.backbone,
        seed=config.seed,
        epochs_run=epochs_run,
        best_val_loss=best,
        history=history,
    )


def _save(model: nn.Module, config: TrainConfig, val_loss: float, path: str | Path) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "backbone": config.backbone,
        "seed": config.seed,
        "best_val_loss": val_loss,
    }
    blob = io.BytesIO()
    torch.save(payload, blob)
    atomic_write_bytes(path, blob.getvalue())
