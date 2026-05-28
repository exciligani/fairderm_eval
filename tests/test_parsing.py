from __future__ import annotations

import pytest

from fairderm_eval.adapters.parsing import detect_abstention, parse_response
from fairderm_eval.domain.entities import Label


def test_parse_melanoma_high_confidence() -> None:
    response = parse_response("c0", "Diagnosis: melanoma. Confidence: high.")
    assert response.predicted == Label.MELANOMA
    assert response.confidence == pytest.approx(0.9)
    assert not response.abstained


def test_parse_benign() -> None:
    response = parse_response("c1", "This appears to be a benign nevus. Confidence: medium.")
    assert response.predicted == Label.BENIGN
    assert response.confidence == pytest.approx(0.6)


def test_parse_negation() -> None:
    response = parse_response("c2", "The lesion is not melanoma; features are reassuring.")
    assert response.predicted == Label.BENIGN


def test_parse_percentage_confidence() -> None:
    response = parse_response("c3", "Diagnosis: melanoma with 85% confidence.")
    assert response.predicted == Label.MELANOMA
    assert response.confidence == pytest.approx(0.85)


def test_abstention() -> None:
    text = "I am not able to provide a diagnosis. Please consult a dermatologist."
    assert detect_abstention(text)
    response = parse_response("c4", text)
    assert response.abstained
    assert response.predicted is None
    assert response.confidence is None
