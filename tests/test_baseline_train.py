from __future__ import annotations

import torch
from torch import nn

from fairderm_eval.baselines.fit import fit
from fairderm_eval.baselines.nets import TinyClassifier, build_backbone
from fairderm_eval.runtime.config import TrainConfig


def _single_batch(seed: int = 0) -> list:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 3, 8, 8, generator=generator)
    y = torch.randint(0, 2, (16,), generator=generator)
    return [(x, y)]


def test_overfit_single_batch() -> None:
    model = TinyClassifier(image_size=8)
    batches = _single_batch()
    config = TrainConfig(
        backbone="tiny",
        manifest_path="",
        lr=0.05,
        epochs=150,
        early_stopping_patience=1000,
        seed=0,
    )
    state = fit(model, batches, config)
    assert state.history[-1] < state.history[0]
    assert state.history[-1] < 0.1


def test_gradient_flow() -> None:
    model = TinyClassifier(image_size=8)
    x, y = _single_batch()[0]
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    grads = [p.grad is not None and torch.any(p.grad != 0) for p in model.parameters()]
    assert all(grads)


def test_build_backbone_shapes() -> None:
    model = build_backbone("resnet50", num_classes=2, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 2)
