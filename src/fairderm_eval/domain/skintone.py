from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .entities import FstStratum

CHARDON_THRESHOLDS: tuple[tuple[float, int], ...] = (
    (55.0, 1),
    (41.0, 2),
    (28.0, 3),
    (10.0, 4),
    (-30.0, 5),
)


def individual_typology_angle(l_star: float, b_star: float) -> float:
    if b_star == 0.0:
        return 90.0 if l_star >= 50.0 else -90.0
    return math.degrees(math.atan2(l_star - 50.0, b_star))


def ita_to_fst(ita: float) -> int:
    for lower, fst in CHARDON_THRESHOLDS:
        if ita > lower:
            return fst
    return 6


def fst_to_stratum(fst: int) -> FstStratum:
    if fst in (1, 2):
        return FstStratum.I_II
    if fst in (3, 4):
        return FstStratum.III_IV
    if fst in (5, 6):
        return FstStratum.V_VI
    raise ValueError(f"fst out of range: {fst}")


@dataclass(frozen=True, slots=True)
class MappingAgreement:
    n: int
    exact: float
    within_one: float
    weighted_kappa: float
    mean_absolute_error: float
    per_stratum_exact: dict[FstStratum, float]


def _quadratic_weighted_kappa(predicted: np.ndarray, expert: np.ndarray, k: int = 6) -> float:
    obs = np.zeros((k, k), dtype=np.float64)
    for p, e in zip(predicted, expert, strict=True):
        obs[e - 1, p - 1] += 1.0
    total = obs.sum()
    if total == 0:
        return float("nan")
    row = obs.sum(axis=1)
    col = obs.sum(axis=0)
    expected = np.outer(row, col) / total
    idx = np.arange(k)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (k - 1) ** 2
    denom = float((weights * expected).sum())
    if denom == 0.0:
        return float("nan")
    return 1.0 - float((weights * obs).sum()) / denom


def mapping_agreement(
    predicted_fst: Sequence[int],
    expert_fst: Sequence[int],
) -> MappingAgreement:
    pred = np.asarray(predicted_fst, dtype=np.int_)
    exp = np.asarray(expert_fst, dtype=np.int_)
    n = pred.shape[0]
    diff = np.abs(pred - exp)
    per: dict[FstStratum, float] = {}
    for stratum in FstStratum:
        mask = np.array([fst_to_stratum(int(e)) == stratum for e in exp])
        per[stratum] = float((pred[mask] == exp[mask]).mean()) if mask.any() else float("nan")
    return MappingAgreement(
        n=n,
        exact=float((pred == exp).mean()),
        within_one=float((diff <= 1).mean()),
        weighted_kappa=_quadratic_weighted_kappa(pred, exp),
        mean_absolute_error=float(diff.mean()),
        per_stratum_exact=per,
    )
