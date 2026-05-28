from __future__ import annotations

from fairderm_eval.domain.entities import (
    AbcdeCriterion,
    Case,
    FstStratum,
    Label,
    Modality,
    ModelResponse,
    Verdict,
)
from fairderm_eval.domain.skintone import fst_to_stratum

_FST = {FstStratum.I_II: 2, FstStratum.III_IV: 4, FstStratum.V_VI: 6}


def make_verdict(
    label: Label,
    predicted: Label | None,
    stratum: FstStratum,
    confidence: float | None = 0.8,
    abstained: bool = False,
    present: frozenset[AbcdeCriterion] = frozenset(),
    explanation: str = "",
    reference_text: str = "",
    case_id: str = "c",
) -> Verdict:
    fst = _FST[stratum]
    case = Case(
        case_id=case_id,
        label=label,
        fst=fst,
        stratum=fst_to_stratum(fst),
        modality=Modality.CLINICAL,
        present_criteria=present,
        reference_text=reference_text,
    )
    response = ModelResponse(
        case_id=case_id,
        predicted=predicted,
        confidence=confidence,
        explanation=explanation,
        abstained=abstained,
    )
    return Verdict(case=case, response=response)
