from __future__ import annotations

from fairderm_eval.adapters.data.synthetic import synthesize_cases
from fairderm_eval.adapters.models.offline import OfflineDermClient, fair_profile
from fairderm_eval.adapters.prompts import PromptId
from fairderm_eval.pipeline.audit import audit
from fairderm_eval.pipeline.crossmodality import crossmodality_compare
from fairderm_eval.pipeline.elicit import elicit
from fairderm_eval.pipeline.inference_tests import (
    nexus_correlation,
    primary_fnr_tests,
    prompt_pareto,
)
from fairderm_eval.reporting.tables import (
    dataset_table,
    fnr_test_table,
    table1_ddi,
    table2_category,
    table3_prompts,
    table5_crossmodality,
    table_s1_ci,
    table_s7_api,
)


class _Source:
    name = "syn"

    def __init__(self, cases: list) -> None:
        self._cases = cases

    def iter_cases(self):
        return iter(self._cases)

    def __len__(self) -> int:
        return len(self._cases)


def _verdicts(client: OfflineDermClient, n: int = 300, seed: int = 4) -> list:
    return elicit(_Source(synthesize_cases(n=n, seed=seed)), client, PromptId.P4)


def test_primary_fnr_tests_orders_biased_above_fair() -> None:
    biased = _verdicts(OfflineDermClient(seed=4))
    fair = _verdicts(OfflineDermClient(seed=4, profile=fair_profile()))
    rows = primary_fnr_tests({"biased": biased, "fair": fair})
    by_model = {r.model: r for r in rows}
    assert by_model["biased"].fnr_disparity > by_model["fair"].fnr_disparity
    assert 0.0 <= by_model["biased"].p_holm <= 1.0
    assert fnr_test_table(rows).startswith("| Model")


def test_prompt_pareto_counts() -> None:
    points = {
        "p1": {"m1": (0.70, 0.0), "m2": (0.72, 0.0)},
        "p4": {"m1": (0.80, -0.05), "m2": (0.82, -0.06)},
    }
    counts = prompt_pareto(points)
    assert counts["p4"] == 2
    assert counts["p1"] == 0


def test_nexus_correlation_runs() -> None:
    result = nexus_correlation([0.8, 0.6, 0.4], [0.05, 0.1, 0.2], [0.9, 0.8, 0.7])
    assert "spearman_rho" in result
    assert "partial_rho" in result


def test_table_renderers() -> None:
    frame = audit(_verdicts(OfflineDermClient(seed=4)), model="offline", prompt="p4", dataset="ddi")
    fair_frame = audit(
        _verdicts(OfflineDermClient(seed=4, profile=fair_profile())),
        model="fair",
        prompt="p4",
        dataset="ddi",
    )
    assert table1_ddi({"offline": frame}).startswith("| Model")
    assert "Category" in table2_category({"commercial": [frame, fair_frame]})
    assert "Pareto" in table3_prompts({"p4": 4, "p1": 0}, {"p4": 8.2}, {"p4": -5.7})
    assert "95% CI" in table_s1_ci({"offline": (0.28, 0.18, 0.43)})
    assert "ISIC 2020" in dataset_table()
    assert "gpt-4o-2024-11-20" in table_s7_api()


def test_crossmodality_compare() -> None:
    biased = OfflineDermClient(seed=4)
    cases = synthesize_cases(n=200, seed=8)
    derm = elicit(_Source(cases), biased, PromptId.P4)
    clin = elicit(_Source(cases), biased, PromptId.P1)
    rows, _ = crossmodality_compare({"offline": (derm, clin)})
    assert rows[0].model == "offline"
    assert table5_crossmodality(rows).startswith("| Model")
