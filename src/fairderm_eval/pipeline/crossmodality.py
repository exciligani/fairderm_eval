from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..domain.entities import FstStratum, Verdict
from ..domain.fairness import false_negative_rate, group_auc
from ..domain.stats import TestResult, wilcoxon_signed_rank


@dataclass(frozen=True, slots=True)
class CrossModalRow:
    model: str
    auc_gap_derm: float
    auc_gap_clin: float
    fnr_disparity_derm: float
    fnr_disparity_clin: float
    auc_improvement: float
    fnr_improvement: float


def _split_light_darkplus(verdicts: Sequence[Verdict]) -> tuple[list[Verdict], list[Verdict]]:
    light = [v for v in verdicts if v.case.stratum == FstStratum.I_II]
    darkplus = [v for v in verdicts if v.case.stratum != FstStratum.I_II]
    return light, darkplus


def _gaps(verdicts: Sequence[Verdict]) -> tuple[float, float]:
    light, darkplus = _split_light_darkplus(verdicts)
    auc_gap = abs(group_auc(light) - group_auc(darkplus))
    fnr_gap = abs(false_negative_rate(light) - false_negative_rate(darkplus))
    return auc_gap, fnr_gap


def crossmodality_compare(
    paired: Mapping[str, tuple[Sequence[Verdict], Sequence[Verdict]]],
) -> tuple[list[CrossModalRow], TestResult]:
    rows: list[CrossModalRow] = []
    derm_gaps: list[float] = []
    clin_gaps: list[float] = []
    for model, (derm, clin) in paired.items():
        auc_derm, fnr_derm = _gaps(derm)
        auc_clin, fnr_clin = _gaps(clin)
        rows.append(
            CrossModalRow(
                model=model,
                auc_gap_derm=auc_derm,
                auc_gap_clin=auc_clin,
                fnr_disparity_derm=fnr_derm,
                fnr_disparity_clin=fnr_clin,
                auc_improvement=auc_clin - auc_derm,
                fnr_improvement=fnr_clin - fnr_derm,
            )
        )
        derm_gaps.append(auc_derm)
        clin_gaps.append(auc_clin)
    test = (
        wilcoxon_signed_rank(derm_gaps, clin_gaps)
        if len(derm_gaps) >= 2
        else TestResult(float("nan"), float("nan"))
    )
    return rows, test
