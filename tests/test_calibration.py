from __future__ import annotations

import pytest

from fairderm_eval.domain.calibration import expected_calibration_error, group_ece
from fairderm_eval.domain.entities import FstStratum, Label

from ._factory import make_verdict


def test_ece_single_bin_hand_value() -> None:
    confidences = [0.9, 0.9]
    correct = [True, False]
    assert expected_calibration_error(confidences, correct, n_bins=10) == pytest.approx(0.4)


def test_ece_perfect_calibration() -> None:
    confidences = [1.0, 1.0, 1.0]
    correct = [True, True, True]
    assert expected_calibration_error(confidences, correct, n_bins=10) == pytest.approx(0.0)


def test_group_ece_uses_confidence() -> None:
    verdicts = [
        make_verdict(Label.MELANOMA, Label.MELANOMA, FstStratum.I_II, confidence=0.9, case_id="0"),
        make_verdict(Label.MELANOMA, Label.BENIGN, FstStratum.I_II, confidence=0.9, case_id="1"),
    ]
    assert group_ece(verdicts, n_bins=10) == pytest.approx(0.4)
