from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..domain.entities import FstStratum, Label, Verdict
from ..domain.stats import (
    cohens_h,
    holm_bonferroni,
    pareto_front,
    partial_spearman,
    spearman_rho,
    two_proportion_ztest,
)


@dataclass(frozen=True, slots=True)
class FnrTestRow:
    model: str
    n_light: int
    n_dark: int
    fnr_light: float
    fnr_dark: float
    fnr_disparity: float
    cohens_h: float
    z: float
    p_raw: float
    p_holm: float


def _missed(verdicts: Sequence[Verdict], stratum: FstStratum) -> tuple[int, int]:
    positives = [
        v
        for v in verdicts
        if v.usable and v.case.label == Label.MELANOMA and v.case.stratum == stratum
    ]
    missed = sum(1 for v in positives if v.response.predicted != Label.MELANOMA)
    return missed, len(positives)


def primary_fnr_tests(per_model: Mapping[str, Sequence[Verdict]]) -> list[FnrTestRow]:
    models = list(per_model)
    raw: list[tuple[str, int, int, int, int, float]] = []
    pvalues: list[float] = []
    for model in models:
        x_light, n_light = _missed(per_model[model], FstStratum.I_II)
        x_dark, n_dark = _missed(per_model[model], FstStratum.V_VI)
        result = two_proportion_ztest(x_light, n_light, x_dark, n_dark)
        raw.append((model, x_light, n_light, x_dark, n_dark, result.statistic))
        pvalues.append(result.pvalue)
    adjusted = holm_bonferroni(pvalues)
    rows: list[FnrTestRow] = []
    for (model, x_light, n_light, x_dark, n_dark, z), p_raw, p_holm in zip(
        raw, pvalues, adjusted, strict=True
    ):
        fnr_light = x_light / n_light if n_light else float("nan")
        fnr_dark = x_dark / n_dark if n_dark else float("nan")
        rows.append(
            FnrTestRow(
                model=model,
                n_light=n_light,
                n_dark=n_dark,
                fnr_light=fnr_light,
                fnr_dark=fnr_dark,
                fnr_disparity=abs(fnr_dark - fnr_light),
                cohens_h=cohens_h(fnr_dark, fnr_light),
                z=z,
                p_raw=p_raw,
                p_holm=float(p_holm),
            )
        )
    return rows


def nexus_correlation(
    explanation_quality: Sequence[float],
    fairness_gap: Sequence[float],
    accuracy: Sequence[float],
) -> dict[str, float]:
    marginal = spearman_rho(explanation_quality, fairness_gap)
    partial = partial_spearman(explanation_quality, fairness_gap, accuracy)
    return {
        "spearman_rho": marginal.statistic,
        "spearman_p": marginal.pvalue,
        "partial_rho": partial.statistic,
        "partial_p": partial.pvalue,
    }


def prompt_pareto(points: Mapping[str, Mapping[str, tuple[float, float]]]) -> dict[str, int]:
    prompts = list(points)
    models: set[str] = set()
    for per_model in points.values():
        models.update(per_model)
    counts = {prompt: 0 for prompt in prompts}
    for model in models:
        labelled = [(p, points[p][model]) for p in prompts if model in points[p]]
        if not labelled:
            continue
        mask = pareto_front([coord for _, coord in labelled])
        for (prompt, _), on_front in zip(labelled, mask, strict=True):
            if on_front:
                counts[prompt] += 1
    return counts
