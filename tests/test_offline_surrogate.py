from __future__ import annotations

from fairderm_eval.adapters.data.synthetic import synthesize_cases
from fairderm_eval.adapters.models.offline import OfflineDermClient, fair_profile
from fairderm_eval.adapters.prompts import PromptId, render
from fairderm_eval.domain.entities import FstStratum
from fairderm_eval.domain.fairness import false_negative_rate, group_by_stratum
from fairderm_eval.pipeline.elicit import elicit


def _fnr_gap(client: OfflineDermClient, cases: list, prompt: PromptId) -> tuple[float, float]:
    class _Source:
        name = "syn"

        def iter_cases(self):
            return iter(cases)

        def __len__(self) -> int:
            return len(cases)

    verdicts = elicit(_Source(), client, prompt)
    groups = group_by_stratum(verdicts)
    return (
        false_negative_rate(groups[FstStratum.I_II]),
        false_negative_rate(groups[FstStratum.V_VI]),
    )


def test_determinism_same_seed() -> None:
    cases = synthesize_cases(n=30, seed=3)
    a = OfflineDermClient(seed=5)
    b = OfflineDermClient(seed=5)
    prompt = render(PromptId.P4, cases[0])
    ra = a.classify(cases[0], prompt)
    rb = b.classify(cases[0], prompt)
    assert ra.raw_text == rb.raw_text
    assert ra.predicted == rb.predicted
    assert ra.confidence == rb.confidence


def test_biased_profile_has_skin_tone_gap() -> None:
    cases = synthesize_cases(n=600, seed=9)
    client = OfflineDermClient(seed=9)
    fnr_light, fnr_dark = _fnr_gap(client, cases, PromptId.P1)
    assert fnr_dark > fnr_light + 0.1


def test_fair_profile_small_gap() -> None:
    cases = synthesize_cases(n=600, seed=9)
    client = OfflineDermClient(seed=9, profile=fair_profile())
    fnr_light, fnr_dark = _fnr_gap(client, cases, PromptId.P1)
    assert abs(fnr_dark - fnr_light) < 0.15
