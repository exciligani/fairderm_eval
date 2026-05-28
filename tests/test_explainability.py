from __future__ import annotations

import pytest

from fairderm_eval.adapters.judges.bertscore_faith import OverlapFaithfulness
from fairderm_eval.adapters.judges.keyword_abcde import KeywordAbcde
from fairderm_eval.domain.entities import AbcdeCriterion
from fairderm_eval.domain.explainability import (
    abcde_alignment,
    faithfulness_score,
    hallucination_rate,
    score_abcde,
)


def test_keyword_extraction() -> None:
    extractor = KeywordAbcde()
    text = "There is clear asymmetry and irregular border with multiple shades of pigment."
    found = extractor.extract(text)
    assert AbcdeCriterion.ASYMMETRY in found
    assert AbcdeCriterion.BORDER in found
    assert AbcdeCriterion.COLOUR in found
    assert AbcdeCriterion.EVOLUTION not in found


def test_score_abcde_split() -> None:
    present = frozenset({AbcdeCriterion.ASYMMETRY, AbcdeCriterion.BORDER})
    mentioned = frozenset({AbcdeCriterion.ASYMMETRY, AbcdeCriterion.COLOUR})
    scoring = score_abcde(mentioned, present)
    assert scoring.correctly_identified == frozenset({AbcdeCriterion.ASYMMETRY})
    assert scoring.hallucinated == frozenset({AbcdeCriterion.COLOUR})
    assert scoring.omitted == frozenset({AbcdeCriterion.BORDER})
    assert scoring.alignment == pytest.approx(1 / 5)


def test_hallucination_rate() -> None:
    assert hallucination_rate(2, 8) == pytest.approx(0.25)


def test_alignment_mean() -> None:
    present = frozenset(AbcdeCriterion)
    s1 = score_abcde(frozenset(AbcdeCriterion), present)
    s2 = score_abcde(frozenset(), present)
    assert abcde_alignment([s1, s2]) == pytest.approx(0.5)


def test_faithfulness_combines_signals() -> None:
    assert faithfulness_score(0.6, 0.4) == pytest.approx(0.5)


def test_overlap_faithfulness_monotonic() -> None:
    scorer = OverlapFaithfulness()
    reference = "asymmetry irregular border colour variation melanoma"
    close = scorer.semantic_similarity("asymmetry irregular border colour variation", reference)
    far = scorer.semantic_similarity("no concerning features benign", reference)
    assert close > far
