from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import median

from ..adapters.data.manifest import DATASETS
from ..domain.entities import FstStratum
from ..domain.skintone import MappingAgreement
from ..pipeline.audit import AuditFrame
from ..pipeline.crossmodality import CrossModalRow
from ..pipeline.inference_tests import FnrTestRow

_PROMPT_LABELS = {
    "p1": "Zero-shot",
    "p2": "Few-shot",
    "p3": "Basic CoT",
    "p4": "ABCDE CoT",
    "p5": "ABCDE CoT + context",
    "p6": "Multi-agent",
}


def _median(values: Sequence[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return median(finite) if finite else float("nan")


_API_METADATA = (
    ("GPT-4o", "gpt-4o-2024-11-20", "Jan 15-28", 850),
    ("GPT-4.1", "gpt-4.1-2025-04-14", "Jan 29-Feb 10", 920),
    ("Claude 3.7 Sonnet", "claude-3-7-sonnet-20250219", "Feb 12-24", 780),
    ("Gemini 2.0 Pro", "gemini-2.0-pro-exp-02-05", "Feb 26-Mar 10", 650),
)


def _f(value: float, places: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{places}f}"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join([head, rule, body])


def dataset_table() -> str:
    rows = [
        [
            spec.display,
            spec.modality.value,
            str(spec.n_total),
            spec.fst_source,
            spec.license,
            spec.url,
        ]
        for spec in DATASETS.values()
    ]
    return md_table(["Dataset", "Modality", "N", "FST source", "Licence", "URL"], rows)


def table1_ddi(frames: Mapping[str, AuditFrame]) -> str:
    rows: list[list[str]] = []
    for model, frame in frames.items():
        light = frame.fairness.per_stratum[FstStratum.I_II]
        dark = frame.fairness.per_stratum[FstStratum.V_VI]
        rows.append(
            [
                model,
                _f(light.accuracy),
                _f(dark.accuracy),
                _f(light.sensitivity),
                _f(dark.sensitivity),
                _f(frame.fairness.fnr_disparity),
                _f(frame.fairness.auc_gap),
                _f(frame.fairness.worst_group_ratio),
            ]
        )
    headers = ["Model", "Acc I-II", "Acc V-VI", "Sens I-II", "Sens V-VI", "dFNR", "AUC gap", "WGR"]
    return md_table(headers, rows)


def table4_explainability(frames: Mapping[str, AuditFrame]) -> str:
    rows: list[list[str]] = []
    for model, frame in frames.items():
        light = frame.explain_by_stratum[FstStratum.I_II]
        dark = frame.explain_by_stratum[FstStratum.V_VI]
        rows.append(
            [
                model,
                _f(light.alignment),
                _f(dark.alignment),
                _f(light.hallucination_rate),
                _f(dark.hallucination_rate),
                _f(light.faithfulness),
                _f(dark.faithfulness),
            ]
        )
    headers = [
        "Model",
        "ABCDE I-II",
        "ABCDE V-VI",
        "Halluc I-II",
        "Halluc V-VI",
        "Faith I-II",
        "Faith V-VI",
    ]
    return md_table(headers, rows)


def table_s3_calibration(frames: Mapping[str, AuditFrame]) -> str:
    rows: list[list[str]] = []
    for model, frame in frames.items():
        rows.append(
            [
                model,
                _f(frame.ece_by_stratum[FstStratum.I_II]),
                _f(frame.ece_by_stratum[FstStratum.V_VI]),
                _f(frame.ece_disparity),
            ]
        )
    return md_table(["Model", "ECE I-II", "ECE V-VI", "dECE"], rows)


def table_s4_abstention(frames: Mapping[str, AuditFrame]) -> str:
    rows: list[list[str]] = []
    for model, frame in frames.items():
        rows.append(
            [
                model,
                _f(frame.abstention_by_stratum[FstStratum.I_II]),
                _f(frame.abstention_by_stratum[FstStratum.III_IV]),
                _f(frame.abstention_by_stratum[FstStratum.V_VI]),
            ]
        )
    return md_table(["Model", "Abst I-II", "Abst III-IV", "Abst V-VI"], rows)


def fnr_test_table(rows: Sequence[FnrTestRow]) -> str:
    body = [
        [
            r.model,
            _f(r.fnr_light),
            _f(r.fnr_dark),
            _f(r.fnr_disparity),
            _f(r.cohens_h),
            _f(r.p_raw),
            _f(r.p_holm),
        ]
        for r in rows
    ]
    headers = ["Model", "FNR I-II", "FNR V-VI", "dFNR", "Cohen h", "p", "p (Holm)"]
    return md_table(headers, body)


def table5_crossmodality(rows: Sequence[CrossModalRow]) -> str:
    body = [
        [
            r.model,
            _f(r.auc_gap_derm),
            _f(r.auc_gap_clin),
            _f(r.fnr_disparity_derm),
            _f(r.fnr_disparity_clin),
            _f(r.auc_improvement),
        ]
        for r in rows
    ]
    headers = ["Model", "AUC gap derm", "AUC gap clin", "dFNR derm", "dFNR clin", "AUC impr"]
    return md_table(headers, body)


def table_s6_tone(agreement: MappingAgreement) -> str:
    rows = [
        ["Exact", _f(agreement.exact)],
        ["Within +/-1", _f(agreement.within_one)],
        ["Weighted kappa", _f(agreement.weighted_kappa)],
        ["MAE (FST units)", _f(agreement.mean_absolute_error)],
    ]
    return md_table(["Metric", "Value"], rows)


def table_s7_api() -> str:
    rows = [[name, version, dates, f"~{cost}"] for name, version, dates, cost in _API_METADATA]
    return md_table(["Model", "API version", "Eval dates", "Cost (USD)"], rows)


def table2_category(frames_by_category: Mapping[str, Sequence[AuditFrame]]) -> str:
    rows: list[list[str]] = []
    for category, frames in frames_by_category.items():
        rows.append(
            [
                category,
                str(len(frames)),
                _f(_median([fr.fairness.auc_gap for fr in frames])),
                _f(_median([fr.fairness.fnr_disparity for fr in frames])),
                _f(_median([fr.fairness.worst_group_ratio for fr in frames])),
            ]
        )
    return md_table(["Category", "N", "Med AUC gap", "Med dFNR", "Med WGR"], rows)


def table3_prompts(
    pareto_counts: Mapping[str, int],
    accuracy_delta: Mapping[str, float],
    fnr_delta: Mapping[str, float],
    n_models: int = 7,
) -> str:
    rows: list[list[str]] = []
    for prompt in sorted(pareto_counts):
        rows.append(
            [
                prompt,
                _PROMPT_LABELS.get(prompt, prompt),
                _f(accuracy_delta.get(prompt, float("nan"))),
                _f(fnr_delta.get(prompt, float("nan"))),
                f"{pareto_counts[prompt]}/{n_models}",
            ]
        )
    return md_table(["Prompt", "Strategy", "dAcc", "dFNR", "Pareto"], rows)


def table_s1_ci(ci_by_model: Mapping[str, tuple[float, float, float]]) -> str:
    rows: list[list[str]] = []
    for model, (point, lo, hi) in ci_by_model.items():
        rows.append([model, _f(point), f"[{_f(lo)}, {_f(hi)}]"])
    return md_table(["Model", "dFNR", "95% CI"], rows)
