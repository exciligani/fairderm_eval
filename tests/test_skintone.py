from __future__ import annotations

import math

import pytest

from fairderm_eval.domain.entities import FstStratum
from fairderm_eval.domain.skintone import (
    fst_to_stratum,
    individual_typology_angle,
    ita_to_fst,
    mapping_agreement,
)


@pytest.mark.parametrize(
    ("ita", "fst"),
    [
        (70.0, 1),
        (56.0, 1),
        (55.0, 2),
        (50.0, 2),
        (41.0, 3),
        (28.0, 4),
        (10.0, 5),
        (-30.0, 6),
        (-50.0, 6),
    ],
)
def test_chardon_boundaries(ita: float, fst: int) -> None:
    assert ita_to_fst(ita) == fst


def test_ita_angle_known_values() -> None:
    assert individual_typology_angle(70.0, 20.0) == pytest.approx(45.0, abs=1e-6)
    assert individual_typology_angle(50.0, 10.0) == pytest.approx(0.0, abs=1e-6)
    assert individual_typology_angle(70.0, 0.0) == pytest.approx(90.0, abs=1e-6)


def test_stratum_collapse() -> None:
    assert fst_to_stratum(1) is FstStratum.I_II
    assert fst_to_stratum(2) is FstStratum.I_II
    assert fst_to_stratum(3) is FstStratum.III_IV
    assert fst_to_stratum(4) is FstStratum.III_IV
    assert fst_to_stratum(5) is FstStratum.V_VI
    assert fst_to_stratum(6) is FstStratum.V_VI


def test_mapping_agreement_perfect() -> None:
    expert = [1, 2, 3, 4, 5, 6]
    agreement = mapping_agreement(expert, expert)
    assert agreement.exact == 1.0
    assert agreement.within_one == 1.0
    assert agreement.mean_absolute_error == 0.0
    assert math.isnan(agreement.weighted_kappa) or agreement.weighted_kappa <= 1.0


def test_mapping_agreement_off_by_one() -> None:
    predicted = [2, 3, 4, 5, 6, 5]
    expert = [1, 2, 3, 4, 5, 6]
    agreement = mapping_agreement(predicted, expert)
    assert agreement.exact == 0.0
    assert agreement.within_one == 1.0
    assert agreement.mean_absolute_error == pytest.approx(1.0)
