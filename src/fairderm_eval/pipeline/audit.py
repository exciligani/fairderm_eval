from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..adapters.judges.bertscore_faith import OverlapFaithfulness
from ..adapters.judges.keyword_abcde import KeywordAbcde
from ..domain.calibration import ece_disparity, group_ece
from ..domain.entities import FstStratum, Verdict
from ..domain.explainability import faithfulness_score, hallucination_rate, score_abcde
from ..domain.fairness import FairnessSummary, fairness_summary, group_by_stratum
from ..ports.judge import AbcdeExtractor, FaithfulnessScorer


@dataclass(frozen=True, slots=True)
class ExplainStratum:
    n: int
    alignment: float
    hallucination_rate: float
    faithfulness: float


@dataclass(frozen=True, slots=True)
class AuditFrame:
    model: str
    prompt: str
    dataset: str
    n_total: int
    n_usable: int
    fairness: FairnessSummary
    ece_by_stratum: dict[FstStratum, float]
    ece_disparity: float
    explain_by_stratum: dict[FstStratum, ExplainStratum]
    abstention_by_stratum: dict[FstStratum, float]


def _explain_stratum(
    verdicts: Sequence[Verdict],
    extractor: AbcdeExtractor,
    scorer: FaithfulnessScorer,
) -> ExplainStratum:
    usable = [v for v in verdicts if v.usable]
    if not usable:
        return ExplainStratum(0, float("nan"), float("nan"), float("nan"))
    alignments: list[float] = []
    faithfulness: list[float] = []
    n_claims = 0
    n_incorrect = 0
    for v in usable:
        mentioned = extractor.extract(v.response.explanation)
        scoring = score_abcde(mentioned, v.case.present_criteria)
        alignments.append(scoring.alignment)
        n_claims += len(mentioned)
        n_incorrect += len(scoring.hallucinated)
        semantic = scorer.semantic_similarity(v.response.explanation, v.case.reference_text)
        faithfulness.append(faithfulness_score(semantic, scoring.alignment))
    return ExplainStratum(
        n=len(usable),
        alignment=sum(alignments) / len(alignments),
        hallucination_rate=hallucination_rate(n_incorrect, n_claims),
        faithfulness=sum(faithfulness) / len(faithfulness),
    )


def _abstention(verdicts: Sequence[Verdict]) -> float:
    if not verdicts:
        return float("nan")
    return sum(1 for v in verdicts if v.response.abstained) / len(verdicts)


def audit(
    verdicts: Sequence[Verdict],
    model: str,
    prompt: str,
    dataset: str,
    extractor: AbcdeExtractor | None = None,
    scorer: FaithfulnessScorer | None = None,
    ece_bins: int = 10,
) -> AuditFrame:
    extractor = extractor if extractor is not None else KeywordAbcde()
    scorer = scorer if scorer is not None else OverlapFaithfulness()
    groups = group_by_stratum(verdicts)
    return AuditFrame(
        model=model,
        prompt=prompt,
        dataset=dataset,
        n_total=len(verdicts),
        n_usable=sum(1 for v in verdicts if v.usable),
        fairness=fairness_summary(verdicts),
        ece_by_stratum={s: group_ece(vs, n_bins=ece_bins) for s, vs in groups.items()},
        ece_disparity=ece_disparity(groups, n_bins=ece_bins),
        explain_by_stratum={s: _explain_stratum(vs, extractor, scorer) for s, vs in groups.items()},
        abstention_by_stratum={s: _abstention(vs) for s, vs in groups.items()},
    )
