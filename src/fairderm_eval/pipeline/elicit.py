from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..adapters.prompts import PromptId, render
from ..domain.entities import (
    ALL_CRITERIA,
    AbcdeCriterion,
    Case,
    FstStratum,
    Label,
    Modality,
    ModelResponse,
    Verdict,
)
from ..domain.skintone import fst_to_stratum
from ..ports.dataset_source import DatasetSource
from ..ports.model_client import ModelClient

_CRIT = {c.value: c for c in AbcdeCriterion}


def elicit(
    source: DatasetSource,
    client: ModelClient,
    prompt_id: PromptId,
    limit: int | None = None,
) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for index, case in enumerate(source.iter_cases()):
        if limit is not None and index >= limit:
            break
        response = client.classify(case, render(prompt_id, case))
        verdicts.append(Verdict(case=case, response=response))
    return verdicts


def verdict_to_row(verdict: Verdict, model: str, prompt: str) -> dict[str, Any]:
    case = verdict.case
    response = verdict.response
    return {
        "model": model,
        "prompt": prompt,
        "case_id": case.case_id,
        "label": int(case.label),
        "fst": case.fst,
        "modality": case.modality.value,
        "present_criteria": [c.value for c in ALL_CRITERIA if c in case.present_criteria],
        "reference_text": case.reference_text,
        "age": case.age,
        "sex": case.sex,
        "anatomical_site": case.anatomical_site,
        "pair_id": case.pair_id,
        "predicted": None if response.predicted is None else int(response.predicted),
        "confidence": response.confidence,
        "explanation": response.explanation,
        "abstained": response.abstained,
    }


def row_to_verdict(row: dict[str, Any]) -> Verdict:
    fst = int(row["fst"])
    criteria = frozenset(_CRIT[v] for v in row.get("present_criteria", []))
    case = Case(
        case_id=row["case_id"],
        label=Label(int(row["label"])),
        fst=fst,
        stratum=fst_to_stratum(fst),
        modality=Modality(row["modality"]),
        present_criteria=criteria,
        reference_text=row.get("reference_text", ""),
        age=row.get("age"),
        sex=row.get("sex"),
        anatomical_site=row.get("anatomical_site"),
        pair_id=row.get("pair_id"),
    )
    predicted = row.get("predicted")
    response = ModelResponse(
        case_id=row["case_id"],
        predicted=None if predicted is None else Label(int(predicted)),
        confidence=row.get("confidence"),
        explanation=row.get("explanation", ""),
        abstained=bool(row.get("abstained", False)),
    )
    return Verdict(case=case, response=response)


def rows_for(verdicts: Iterable[Verdict], model: str, prompt: str) -> list[dict[str, Any]]:
    return [verdict_to_row(v, model, prompt) for v in verdicts]


def stratum_of(row: dict[str, Any]) -> FstStratum:
    return fst_to_stratum(int(row["fst"]))
