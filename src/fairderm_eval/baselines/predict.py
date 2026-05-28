from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ..domain.entities import Case, Label, ModelResponse, Verdict


def melanoma_probabilities(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
    return probs[:, int(Label.MELANOMA)]


def verdict_from_probability(case: Case, p_melanoma: float, threshold: float = 0.5) -> Verdict:
    predicted = Label.MELANOMA if p_melanoma >= threshold else Label.BENIGN
    confidence = p_melanoma if predicted == Label.MELANOMA else 1.0 - p_melanoma
    response = ModelResponse(
        case_id=case.case_id,
        predicted=predicted,
        confidence=float(confidence),
        explanation="",
        abstained=False,
    )
    return Verdict(case=case, response=response)


def predict(model: nn.Module, images: torch.Tensor, cases: Sequence[Case]) -> list[Verdict]:
    probs = melanoma_probabilities(model, images)
    return [
        verdict_from_probability(case, float(prob))
        for case, prob in zip(cases, probs.tolist(), strict=True)
    ]
