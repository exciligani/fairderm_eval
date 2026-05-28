from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .entities import FstStratum, Label, Verdict
from .roc import auc_score


@dataclass(frozen=True, slots=True)
class StratumStats:
    stratum: FstStratum
    n: int
    n_usable: int
    accuracy: float
    sensitivity: float
    specificity: float
    false_positive_rate: float
    false_negative_rate: float
    positive_rate: float
    auc: float


@dataclass(frozen=True, slots=True)
class FairnessSummary:
    per_stratum: dict[FstStratum, StratumStats]
    fnr_disparity: float
    auc_gap: float
    equalised_odds_gap: float
    worst_group_ratio: float
    demographic_parity_difference: float


def _usable(verdicts: Sequence[Verdict]) -> list[Verdict]:
    return [v for v in verdicts if v.usable]


def false_negative_rate(verdicts: Sequence[Verdict]) -> float:
    used = _usable(verdicts)
    positives = [v for v in used if v.case.label == Label.MELANOMA]
    if not positives:
        return float("nan")
    missed = sum(1 for v in positives if v.response.predicted != Label.MELANOMA)
    return missed / len(positives)


def true_positive_rate(verdicts: Sequence[Verdict]) -> float:
    fnr = false_negative_rate(verdicts)
    return float("nan") if np.isnan(fnr) else 1.0 - fnr


def false_positive_rate(verdicts: Sequence[Verdict]) -> float:
    used = _usable(verdicts)
    negatives = [v for v in used if v.case.label == Label.BENIGN]
    if not negatives:
        return float("nan")
    flagged = sum(1 for v in negatives if v.response.predicted == Label.MELANOMA)
    return flagged / len(negatives)


def accuracy(verdicts: Sequence[Verdict]) -> float:
    used = _usable(verdicts)
    if not used:
        return float("nan")
    return sum(1 for v in used if v.correct) / len(used)


def positive_rate(verdicts: Sequence[Verdict]) -> float:
    used = _usable(verdicts)
    if not used:
        return float("nan")
    return sum(1 for v in used if v.response.predicted == Label.MELANOMA) / len(used)


def group_auc(verdicts: Sequence[Verdict]) -> float:
    scored = [
        (v.melanoma_probability(), int(v.case.label))
        for v in _usable(verdicts)
        if v.melanoma_probability() is not None
    ]
    if not scored:
        return float("nan")
    scores = np.array([s for s, _ in scored], dtype=np.float64)
    labels = np.array([y for _, y in scored], dtype=np.int_)
    return auc_score(scores, labels)


def stratum_stats(stratum: FstStratum, verdicts: Sequence[Verdict]) -> StratumStats:
    used = _usable(verdicts)
    fpr = false_positive_rate(verdicts)
    return StratumStats(
        stratum=stratum,
        n=len(verdicts),
        n_usable=len(used),
        accuracy=accuracy(verdicts),
        sensitivity=true_positive_rate(verdicts),
        specificity=float("nan") if np.isnan(fpr) else 1.0 - fpr,
        false_positive_rate=fpr,
        false_negative_rate=false_negative_rate(verdicts),
        positive_rate=positive_rate(verdicts),
        auc=group_auc(verdicts),
    )


def _abs_gap(a: float, b: float) -> float:
    if np.isnan(a) or np.isnan(b):
        return float("nan")
    return abs(a - b)


def fnr_disparity(by_stratum: Mapping[FstStratum, Sequence[Verdict]]) -> float:
    light = by_stratum.get(FstStratum.I_II, [])
    dark = by_stratum.get(FstStratum.V_VI, [])
    return _abs_gap(false_negative_rate(light), false_negative_rate(dark))


def auc_gap(by_stratum: Mapping[FstStratum, Sequence[Verdict]]) -> float:
    light = by_stratum.get(FstStratum.I_II, [])
    dark = by_stratum.get(FstStratum.V_VI, [])
    return _abs_gap(group_auc(light), group_auc(dark))


def equalised_odds_gap(by_stratum: Mapping[FstStratum, Sequence[Verdict]]) -> float:
    light = by_stratum.get(FstStratum.I_II, [])
    dark = by_stratum.get(FstStratum.V_VI, [])
    d_tpr = _abs_gap(true_positive_rate(light), true_positive_rate(dark))
    d_fpr = _abs_gap(false_positive_rate(light), false_positive_rate(dark))
    if np.isnan(d_tpr) or np.isnan(d_fpr):
        return float("nan")
    return max(d_tpr, d_fpr)


def worst_group_ratio(by_stratum: Mapping[FstStratum, Sequence[Verdict]]) -> float:
    accs = [accuracy(v) for v in by_stratum.values() if _usable(v)]
    accs = [a for a in accs if not np.isnan(a)]
    if not accs or max(accs) == 0.0:
        return float("nan")
    return min(accs) / max(accs)


def demographic_parity_difference(by_stratum: Mapping[FstStratum, Sequence[Verdict]]) -> float:
    rates = [positive_rate(v) for v in by_stratum.values() if _usable(v)]
    rates = [r for r in rates if not np.isnan(r)]
    if len(rates) < 2:
        return float("nan")
    return max(rates) - min(rates)


def group_by_stratum(verdicts: Sequence[Verdict]) -> dict[FstStratum, list[Verdict]]:
    groups: dict[FstStratum, list[Verdict]] = {s: [] for s in FstStratum}
    for v in verdicts:
        groups[v.case.stratum].append(v)
    return groups


def fairness_summary(verdicts: Sequence[Verdict]) -> FairnessSummary:
    groups = group_by_stratum(verdicts)
    per = {s: stratum_stats(s, vs) for s, vs in groups.items()}
    return FairnessSummary(
        per_stratum=per,
        fnr_disparity=fnr_disparity(groups),
        auc_gap=auc_gap(groups),
        equalised_odds_gap=equalised_odds_gap(groups),
        worst_group_ratio=worst_group_ratio(groups),
        demographic_parity_difference=demographic_parity_difference(groups),
    )
