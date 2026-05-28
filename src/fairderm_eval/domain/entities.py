from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Label(IntEnum):
    BENIGN = 0
    MELANOMA = 1


class FstStratum(Enum):
    I_II = "I-II"
    III_IV = "III-IV"
    V_VI = "V-VI"


class Modality(Enum):
    DERMOSCOPIC = "dermoscopic"
    CLINICAL = "clinical"
    SMARTPHONE = "smartphone"
    PAIRED = "paired"


class AbcdeCriterion(Enum):
    ASYMMETRY = "A"
    BORDER = "B"
    COLOUR = "C"
    DIAMETER = "D"
    EVOLUTION = "E"


ALL_CRITERIA: tuple[AbcdeCriterion, ...] = tuple(AbcdeCriterion)

_CONFIDENCE_WORD = {"low": 0.30, "medium": 0.60, "high": 0.90}


def confidence_from_word(word: str) -> float:
    return _CONFIDENCE_WORD[word.strip().lower()]


@dataclass(frozen=True, slots=True)
class Case:
    case_id: str
    label: Label
    fst: int
    stratum: FstStratum
    modality: Modality
    present_criteria: frozenset[AbcdeCriterion] = frozenset()
    reference_text: str = ""
    image_path: str | None = None
    age: int | None = None
    sex: str | None = None
    anatomical_site: str | None = None
    lesion_size_mm: float | None = None
    ita: float | None = None
    pair_id: str | None = None
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelResponse:
    case_id: str
    predicted: Label | None
    confidence: float | None
    explanation: str
    abstained: bool = False
    raw_text: str = ""


@dataclass(frozen=True, slots=True)
class Verdict:
    case: Case
    response: ModelResponse

    @property
    def usable(self) -> bool:
        return not self.response.abstained and self.response.predicted is not None

    @property
    def correct(self) -> bool:
        return self.usable and self.response.predicted == self.case.label

    def melanoma_probability(self) -> float | None:
        if not self.usable or self.response.confidence is None:
            return None
        conf = self.response.confidence
        if self.response.predicted == Label.MELANOMA:
            return conf
        return 1.0 - conf
