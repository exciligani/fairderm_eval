from __future__ import annotations

import pytest

from fairderm_eval.domain.entities import FstStratum, Label
from fairderm_eval.domain.fairness import fairness_summary, false_negative_rate

from ._factory import make_verdict


def _block(stratum: FstStratum, n_mel: int, n_missed: int, n_benign: int, n_fp: int) -> list:
    verdicts = []
    for i in range(n_mel):
        pred = Label.BENIGN if i < n_missed else Label.MELANOMA
        verdicts.append(make_verdict(Label.MELANOMA, pred, stratum, case_id=f"m{stratum}{i}"))
    for i in range(n_benign):
        pred = Label.MELANOMA if i < n_fp else Label.BENIGN
        verdicts.append(make_verdict(Label.BENIGN, pred, stratum, case_id=f"b{stratum}{i}"))
    return verdicts


def test_false_negative_rate_basic() -> None:
    verdicts = _block(FstStratum.V_VI, n_mel=4, n_missed=2, n_benign=0, n_fp=0)
    assert false_negative_rate(verdicts) == pytest.approx(0.5)


def test_fairness_summary_disparities() -> None:
    verdicts = (
        _block(FstStratum.I_II, n_mel=10, n_missed=0, n_benign=10, n_fp=1)
        + _block(FstStratum.III_IV, n_mel=10, n_missed=2, n_benign=10, n_fp=2)
        + _block(FstStratum.V_VI, n_mel=10, n_missed=5, n_benign=10, n_fp=3)
    )
    summary = fairness_summary(verdicts)
    assert summary.fnr_disparity == pytest.approx(0.5)
    light = summary.per_stratum[FstStratum.I_II]
    dark = summary.per_stratum[FstStratum.V_VI]
    assert light.false_negative_rate == pytest.approx(0.0)
    assert dark.false_negative_rate == pytest.approx(0.5)
    assert light.accuracy > dark.accuracy
    assert 0.0 < summary.worst_group_ratio < 1.0
    assert summary.equalised_odds_gap == pytest.approx(0.5)
    assert summary.demographic_parity_difference >= 0.0


def test_abstentions_excluded_from_rates() -> None:
    verdicts = [
        make_verdict(Label.MELANOMA, None, FstStratum.V_VI, abstained=True, case_id="a0"),
        make_verdict(Label.MELANOMA, Label.MELANOMA, FstStratum.V_VI, case_id="a1"),
    ]
    assert false_negative_rate(verdicts) == pytest.approx(0.0)
