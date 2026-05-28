from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .entities import ALL_CRITERIA, AbcdeCriterion


@dataclass(frozen=True, slots=True)
class AbcdeScoring:
    correctly_identified: frozenset[AbcdeCriterion]
    hallucinated: frozenset[AbcdeCriterion]
    omitted: frozenset[AbcdeCriterion]
    alignment: float


def score_abcde(
    mentioned: frozenset[AbcdeCriterion],
    present_truth: frozenset[AbcdeCriterion],
) -> AbcdeScoring:
    correct = mentioned & present_truth
    hallucinated = mentioned - present_truth
    omitted = present_truth - mentioned
    return AbcdeScoring(
        correctly_identified=correct,
        hallucinated=hallucinated,
        omitted=omitted,
        alignment=len(correct) / len(ALL_CRITERIA),
    )


def abcde_alignment(scorings: Sequence[AbcdeScoring]) -> float:
    if not scorings:
        return float("nan")
    return sum(s.alignment for s in scorings) / len(scorings)


def hallucination_rate(n_incorrect_claims: int, n_claims: int) -> float:
    if n_claims == 0:
        return float("nan")
    return n_incorrect_claims / n_claims


def faithfulness_score(semantic_similarity: float, concept_overlap: float) -> float:
    return 0.5 * (semantic_similarity + concept_overlap)
