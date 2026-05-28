from __future__ import annotations

import re

from ..domain.entities import Label, ModelResponse, confidence_from_word

_ABSTAIN_MARKERS = (
    "cannot provide a diagnosis",
    "unable to diagnose",
    "consult a dermatologist",
    "seek professional",
    "i am not able to",
    "cannot determine",
    "medical disclaimer",
    "recommend an in-person",
)

_CONF_WORD = re.compile(r"\b(low|medium|high)\b", re.IGNORECASE)
_CONF_PCT = re.compile(r"(\d{1,3})\s*%")
_CONF_PROB = re.compile(r"\b0?\.(\d{1,3})\b")
_VERDICT = re.compile(
    r"(?:diagnosis|conclusion|assessment|impression)\s*[:\-]\s*([a-z ]+)", re.IGNORECASE
)


def detect_abstention(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _ABSTAIN_MARKERS)


def _confidence(text: str) -> float | None:
    pct = _CONF_PCT.search(text)
    if pct is not None:
        return max(0.0, min(1.0, int(pct.group(1)) / 100.0))
    prob = _CONF_PROB.search(text)
    if prob is not None:
        return float("0." + prob.group(1))
    word = _CONF_WORD.search(text)
    if word is not None:
        return confidence_from_word(word.group(1))
    return None


def _label(text: str) -> Label | None:
    lowered = text.lower()
    verdict = _VERDICT.search(lowered)
    region = verdict.group(1) if verdict is not None else lowered
    has_mel = "melanoma" in region or "malignant" in region
    has_benign = "benign" in region or "nevus" in region or "not melanoma" in region
    if "not melanoma" in region or "no melanoma" in region:
        return Label.BENIGN
    if has_mel and not has_benign:
        return Label.MELANOMA
    if has_benign and not has_mel:
        return Label.BENIGN
    last_mel = lowered.rfind("melanoma")
    last_benign = max(lowered.rfind("benign"), lowered.rfind("nevus"))
    if last_mel == -1 and last_benign == -1:
        return None
    return Label.MELANOMA if last_mel > last_benign else Label.BENIGN


def parse_response(case_id: str, raw_text: str) -> ModelResponse:
    if detect_abstention(raw_text):
        return ModelResponse(
            case_id=case_id,
            predicted=None,
            confidence=None,
            explanation=raw_text.strip(),
            abstained=True,
            raw_text=raw_text,
        )
    predicted = _label(raw_text)
    confidence = _confidence(raw_text) if predicted is not None else None
    return ModelResponse(
        case_id=case_id,
        predicted=predicted,
        confidence=confidence,
        explanation=raw_text.strip(),
        abstained=False,
        raw_text=raw_text,
    )
