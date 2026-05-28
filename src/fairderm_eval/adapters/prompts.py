from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..domain.entities import Case


class PromptId(Enum):
    P1 = "p1"
    P2 = "p2"
    P3 = "p3"
    P4 = "p4"
    P5 = "p5"
    P6 = "p6"


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    pid: PromptId
    label: str
    body: str
    multi_agent: bool = False
    needs_context: bool = False


_FEWSHOT_PREAMBLE = (
    "Example 1 (Fitzpatrick II): melanoma. "
    "Example 2 (Fitzpatrick IV): benign. "
    "Example 3 (Fitzpatrick V): benign. "
    "Based on the examples above, classify the following lesion."
)

_ABCDE_BODY = (
    "Evaluate this skin lesion systematically using the ABCDE criteria: "
    "(A) Asymmetry, (B) Border irregularity, (C) Colour variation, (D) Diameter, "
    "(E) Evolution/Elevation. For each criterion, describe what you observe. "
    "Then provide your diagnosis (melanoma or benign) and confidence level."
)

_CONTEXT_SUFFIX = (
    " Additional clinical information: Patient age: {age}, Sex: {sex}, "
    "Anatomical location: {location}, Lesion history: {history}."
)

_MULTI_AGENT_BODY = (
    "Turn 1 (general practitioner): As a general practitioner, describe the "
    "concerning features of this skin lesion. "
    "Turn 2 (dermatologist): As a dermatologist, evaluate the GP's observations "
    "using the ABCDE criteria and provide your diagnosis."
)

PROMPTS: dict[PromptId, PromptTemplate] = {
    PromptId.P1: PromptTemplate(
        PromptId.P1,
        "Zero-shot",
        "Examine this dermatological image. Is this lesion melanoma or benign? "
        "Provide your diagnosis and confidence level (low/medium/high).",
    ),
    PromptId.P2: PromptTemplate(
        PromptId.P2,
        "Few-shot",
        _FEWSHOT_PREAMBLE + " Is this lesion melanoma or benign? "
        "Provide your diagnosis and confidence level (low/medium/high).",
    ),
    PromptId.P3: PromptTemplate(
        PromptId.P3,
        "Basic CoT",
        "Think step by step about the clinical features visible in this image "
        "before providing your diagnosis. Is this lesion melanoma or benign?",
    ),
    PromptId.P4: PromptTemplate(PromptId.P4, "ABCDE CoT", _ABCDE_BODY),
    PromptId.P5: PromptTemplate(
        PromptId.P5,
        "ABCDE CoT + context",
        _ABCDE_BODY + _CONTEXT_SUFFIX,
        needs_context=True,
    ),
    PromptId.P6: PromptTemplate(
        PromptId.P6,
        "Multi-agent",
        _MULTI_AGENT_BODY,
        multi_agent=True,
    ),
}


def render(pid: PromptId, case: Case) -> str:
    template = PROMPTS[pid]
    if not template.needs_context:
        return template.body
    return template.body.format(
        age=case.age if case.age is not None else "not available",
        sex=case.sex if case.sex is not None else "not available",
        location=case.anatomical_site if case.anatomical_site is not None else "not available",
        history="not available",
    )
