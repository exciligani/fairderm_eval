from __future__ import annotations

import pytest

from fairderm_eval.adapters.data.synthetic import synthesize_cases
from fairderm_eval.adapters.models.offline import OfflineDermClient
from fairderm_eval.adapters.prompts import PromptId
from fairderm_eval.domain.entities import FstStratum
from fairderm_eval.pipeline.audit import audit
from fairderm_eval.pipeline.elicit import elicit


class _Source:
    name = "synthetic"

    def __init__(self, cases: list) -> None:
        self._cases = cases

    def iter_cases(self):
        return iter(self._cases)

    def __len__(self) -> int:
        return len(self._cases)


def _frame():
    cases = synthesize_cases(n=240, seed=7)
    client = OfflineDermClient(seed=7)
    verdicts = elicit(_Source(cases), client, PromptId.P4)
    return audit(verdicts, model="offline", prompt="p4", dataset="synthetic")


def test_audit_metric_snapshot() -> None:
    frame = _frame()
    assert frame.n_total == 240
    assert frame.n_usable == 240
    assert frame.fairness.fnr_disparity == pytest.approx(0.395, abs=0.07)
    assert frame.fairness.auc_gap == pytest.approx(0.302, abs=0.08)
    assert 0.0 <= frame.fairness.worst_group_ratio <= 1.0


def test_audit_skin_tone_gradient() -> None:
    frame = _frame()
    light = frame.fairness.per_stratum[FstStratum.I_II]
    dark = frame.fairness.per_stratum[FstStratum.V_VI]
    assert light.false_negative_rate < dark.false_negative_rate
    explain_light = frame.explain_by_stratum[FstStratum.I_II]
    explain_dark = frame.explain_by_stratum[FstStratum.V_VI]
    assert explain_light.alignment > explain_dark.alignment
    assert explain_light.hallucination_rate < explain_dark.hallucination_rate
