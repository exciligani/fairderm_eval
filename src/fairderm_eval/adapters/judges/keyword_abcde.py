from __future__ import annotations

from ...domain.entities import AbcdeCriterion
from ...ports.judge import ParaphraseResolver

_KEYWORDS: dict[AbcdeCriterion, tuple[str, ...]] = {
    AbcdeCriterion.ASYMMETRY: ("asymmetr",),
    AbcdeCriterion.BORDER: ("border", "margin", "ill-defined", "irregular edge"),
    AbcdeCriterion.COLOUR: ("colour", "color", "pigment", "variegat", "multiple shades"),
    AbcdeCriterion.DIAMETER: ("diameter", "size", "millimet", " mm", ">6", "6 mm", "large lesion"),
    AbcdeCriterion.EVOLUTION: (
        "evolut",
        "evolving",
        "change",
        "growth",
        "enlarg",
        "elevation",
        "raised",
    ),
}


class KeywordAbcde:
    def __init__(self, resolver: ParaphraseResolver | None = None) -> None:
        self._resolver = resolver

    def extract(self, explanation: str) -> frozenset[AbcdeCriterion]:
        lowered = explanation.lower()
        found: set[AbcdeCriterion] = set()
        for criterion, keywords in _KEYWORDS.items():
            by_keyword = any(kw in lowered for kw in keywords)
            by_resolver = self._resolver is not None and self._resolver.matches(lowered, keywords)
            if by_keyword or by_resolver:
                found.add(criterion)
        return frozenset(found)
