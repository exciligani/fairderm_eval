from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .entities import FstStratum, Verdict


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 10,
) -> float:
    if len(confidences) == 0:
        return float("nan")
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = conf.shape[0]
    ece = 0.0
    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        in_bin = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        weight = int(in_bin.sum())
        if weight == 0:
            continue
        ece += (weight / total) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))
    return ece


def _confidence_correct(verdicts: Sequence[Verdict]) -> tuple[list[float], list[bool]]:
    conf: list[float] = []
    correct: list[bool] = []
    for v in verdicts:
        if not v.usable or v.response.confidence is None:
            continue
        conf.append(v.response.confidence)
        correct.append(v.correct)
    return conf, correct


def group_ece(verdicts: Sequence[Verdict], n_bins: int = 10) -> float:
    conf, correct = _confidence_correct(verdicts)
    return expected_calibration_error(conf, correct, n_bins=n_bins)


def ece_disparity(by_stratum: Mapping[FstStratum, Sequence[Verdict]], n_bins: int = 10) -> float:
    light = group_ece(by_stratum.get(FstStratum.I_II, []), n_bins=n_bins)
    dark = group_ece(by_stratum.get(FstStratum.V_VI, []), n_bins=n_bins)
    if np.isnan(light) or np.isnan(dark):
        return float("nan")
    return abs(light - dark)
