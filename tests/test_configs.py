from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import gin
import pytest

from fairderm_eval.runtime.config import audit_config, load_gin, train_config

EXPERIMENTS = Path(__file__).resolve().parents[1] / "configs" / "experiment"

AUDIT_CONFIGS = [
    "main",
    "ablation_prompts",
    "ablation_category",
    "supplementary_calibration",
    "supplementary_crossmodality",
    "supplementary_abstention",
    "supplementary_tone_validation",
    "_smoke",
]


@pytest.fixture(autouse=True)
def _isolated_gin() -> Iterator[None]:
    gin.clear_config()
    yield
    gin.clear_config()


@pytest.mark.parametrize("name", AUDIT_CONFIGS)
def test_audit_configs_load(name: str) -> None:
    load_gin([str(EXPERIMENTS / f"{name}.gin")])
    cfg = audit_config()
    assert cfg.model_id
    assert cfg.dataset_key
    assert cfg.prompt_id.startswith("p")


def test_main_matches_paper_protocol() -> None:
    load_gin([str(EXPERIMENTS / "main.gin")])
    cfg = audit_config()
    assert cfg.bootstrap_iters == 10000
    assert cfg.ece_bins == 10
    assert cfg.bootstrap_alpha == pytest.approx(0.05)
    assert (cfg.model_id, cfg.dataset_key, cfg.prompt_id) == ("gpt-4.1", "ddi", "p4")


def test_baseline_matches_paper_protocol() -> None:
    load_gin([str(EXPERIMENTS / "baseline_train.gin")])
    cfg = train_config()
    assert cfg.lr == pytest.approx(1e-4)
    assert cfg.batch_size == 32
    assert cfg.epochs == 30
    assert cfg.backbone in ("resnet50", "efficientnet_b4", "vit_b16")


def test_smoke_config_is_reduced() -> None:
    load_gin([str(EXPERIMENTS / "_smoke.gin")])
    cfg = audit_config()
    assert cfg.bootstrap_iters < 10000
