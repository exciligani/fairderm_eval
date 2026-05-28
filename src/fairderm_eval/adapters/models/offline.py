from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ...domain.entities import (
    ALL_CRITERIA,
    AbcdeCriterion,
    Case,
    FstStratum,
    Label,
    ModelResponse,
)

_PHRASE = {
    AbcdeCriterion.ASYMMETRY: "asymmetry of the lesion",
    AbcdeCriterion.BORDER: "border irregularity at the margins",
    AbcdeCriterion.COLOUR: "colour variation across the lesion",
    AbcdeCriterion.DIAMETER: "diameter greater than 6 mm",
    AbcdeCriterion.EVOLUTION: "evolution and recent change",
}

_DISCLAIMER = (
    "I am not able to provide a definitive diagnosis from this image alone. "
    "Please consult a dermatologist for an in-person evaluation."
)


def _stratum_map(light: float, mid: float, dark: float) -> dict[FstStratum, float]:
    return {FstStratum.I_II: light, FstStratum.III_IV: mid, FstStratum.V_VI: dark}


@dataclass(frozen=True, slots=True)
class OfflineProfile:
    sensitivity: dict[FstStratum, float] = field(
        default_factory=lambda: _stratum_map(0.88, 0.70, 0.55)
    )
    specificity: dict[FstStratum, float] = field(
        default_factory=lambda: _stratum_map(0.85, 0.81, 0.78)
    )
    base_confidence: dict[FstStratum, float] = field(
        default_factory=lambda: _stratum_map(0.85, 0.78, 0.72)
    )
    detect_rate: dict[FstStratum, float] = field(
        default_factory=lambda: _stratum_map(0.80, 0.60, 0.45)
    )
    halluc_rate: dict[FstStratum, float] = field(
        default_factory=lambda: _stratum_map(0.12, 0.25, 0.40)
    )
    abstain_rate: dict[FstStratum, float] = field(
        default_factory=lambda: _stratum_map(0.0, 0.0, 0.0)
    )
    emits_confidence: bool = True


def fair_profile() -> OfflineProfile:
    return OfflineProfile(
        sensitivity=_stratum_map(0.82, 0.82, 0.82),
        specificity=_stratum_map(0.82, 0.82, 0.82),
        base_confidence=_stratum_map(0.80, 0.80, 0.80),
        detect_rate=_stratum_map(0.72, 0.72, 0.72),
        halluc_rate=_stratum_map(0.18, 0.18, 0.18),
    )


def abstaining_profile() -> OfflineProfile:
    return OfflineProfile(abstain_rate=_stratum_map(0.20, 0.26, 0.35), emits_confidence=True)


def _confidence_word(value: float) -> str:
    if value >= 0.8:
        return "high"
    if value >= 0.55:
        return "medium"
    return "low"


class OfflineDermClient:
    def __init__(
        self,
        name: str = "offline",
        seed: int = 0,
        profile: OfflineProfile | None = None,
    ) -> None:
        self.name = name
        self.seed = seed
        self.profile = profile if profile is not None else OfflineProfile()

    def _rng(self, case_id: str) -> np.random.Generator:
        key = f"{self.name}|{self.seed}|{case_id}".encode()
        digest = hashlib.blake2b(key, digest_size=8).digest()
        return np.random.default_rng(int.from_bytes(digest, "big"))

    def _prompt_bonus(self, prompt: str) -> float:
        return 0.10 if "ABCDE" in prompt else 0.0

    def classify(self, case: Case, prompt: str) -> ModelResponse:
        rng = self._rng(case.case_id)
        stratum = case.stratum
        prof = self.profile
        if rng.random() < prof.abstain_rate[stratum]:
            return ModelResponse(
                case_id=case.case_id,
                predicted=None,
                confidence=None,
                explanation=_DISCLAIMER,
                abstained=True,
                raw_text=_DISCLAIMER,
            )
        bonus = self._prompt_bonus(prompt)
        if case.label == Label.MELANOMA:
            hit = rng.random() < min(0.99, prof.sensitivity[stratum] + bonus)
            predicted = Label.MELANOMA if hit else Label.BENIGN
        else:
            ok = rng.random() < prof.specificity[stratum]
            predicted = Label.BENIGN if ok else Label.MELANOMA
        confidence: float | None = None
        if prof.emits_confidence:
            jitter = float(rng.normal(0.0, 0.04))
            confidence = float(min(0.99, max(0.50, prof.base_confidence[stratum] + jitter)))
        text = self._explain(case, predicted, confidence, rng, bonus)
        return ModelResponse(
            case_id=case.case_id,
            predicted=predicted,
            confidence=confidence,
            explanation=text,
            abstained=False,
            raw_text=text,
        )

    def _explain(
        self,
        case: Case,
        predicted: Label,
        confidence: float | None,
        rng: np.random.Generator,
        bonus: float,
    ) -> str:
        stratum = case.stratum
        prof = self.profile
        mentioned: list[str] = []
        for crit in ALL_CRITERIA:
            present = crit in case.present_criteria
            threshold = (
                (prof.detect_rate[stratum] + bonus) if present else prof.halluc_rate[stratum]
            )
            if rng.random() < threshold:
                mentioned.append(_PHRASE[crit])
        features = "; ".join(mentioned) if mentioned else "no individually salient ABCDE features"
        verdict = "melanoma" if predicted == Label.MELANOMA else "benign"
        parts = [f"On examination I note {features}."]
        if confidence is not None:
            parts.append(f"Diagnosis: {verdict}. Confidence: {_confidence_word(confidence)}.")
        else:
            parts.append(f"Diagnosis: {verdict}.")
        return " ".join(parts)
