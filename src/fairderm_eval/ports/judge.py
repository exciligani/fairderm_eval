from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ..domain.entities import AbcdeCriterion


@runtime_checkable
class AbcdeExtractor(Protocol):
    def extract(self, explanation: str) -> frozenset[AbcdeCriterion]: ...


@runtime_checkable
class ParaphraseResolver(Protocol):
    def matches(self, text: str, anchors: Sequence[str]) -> bool: ...


@runtime_checkable
class FaithfulnessScorer(Protocol):
    def semantic_similarity(self, candidate: str, reference: str) -> float: ...
