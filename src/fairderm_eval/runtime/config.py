from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import gin

F = TypeVar("F", bound=Callable[..., Any])


def configurable(fn: F) -> F:
    return cast(F, gin.configurable(fn))


@dataclass(frozen=True, slots=True)
class AuditConfig:
    model_id: str
    dataset_key: str
    manifest_path: str
    prompt_id: str
    model_seed: int = 0
    ece_bins: int = 10
    bootstrap_iters: int = 10000
    bootstrap_alpha: float = 0.05
    bootstrap_seed: int = 0


@dataclass(frozen=True, slots=True)
class TrainConfig:
    backbone: str
    manifest_path: str
    lr: float = 1e-4
    batch_size: int = 32
    epochs: int = 30
    early_stopping_patience: int = 5
    amp: bool = False
    seed: int = 0
    num_classes: int = 2
    image_size: int = 224


@configurable
def audit_config(
    model_id: str = "offline",
    dataset_key: str = "ddi",
    manifest_path: str = "",
    prompt_id: str = "p4",
    model_seed: int = 0,
    ece_bins: int = 10,
    bootstrap_iters: int = 10000,
    bootstrap_alpha: float = 0.05,
    bootstrap_seed: int = 0,
) -> AuditConfig:
    return AuditConfig(
        model_id=model_id,
        dataset_key=dataset_key,
        manifest_path=manifest_path,
        prompt_id=prompt_id,
        model_seed=model_seed,
        ece_bins=ece_bins,
        bootstrap_iters=bootstrap_iters,
        bootstrap_alpha=bootstrap_alpha,
        bootstrap_seed=bootstrap_seed,
    )


@configurable
def train_config(
    backbone: str = "resnet50",
    manifest_path: str = "",
    lr: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 30,
    early_stopping_patience: int = 5,
    amp: bool = False,
    seed: int = 0,
    num_classes: int = 2,
    image_size: int = 224,
) -> TrainConfig:
    return TrainConfig(
        backbone=backbone,
        manifest_path=manifest_path,
        lr=lr,
        batch_size=batch_size,
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        amp=amp,
        seed=seed,
        num_classes=num_classes,
        image_size=image_size,
    )


def load_gin(files: Sequence[str] = (), bindings: Sequence[str] = ()) -> None:
    gin.parse_config_files_and_bindings(list(files), list(bindings), finalize_config=False)
