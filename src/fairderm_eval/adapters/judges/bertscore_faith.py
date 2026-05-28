from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z]+")
_STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "and",
        "or",
        "is",
        "this",
        "with",
        "to",
        "in",
        "on",
        "no",
        "show",
        "shows",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 2}


class OverlapFaithfulness:
    def semantic_similarity(self, candidate: str, reference: str) -> float:
        a = _content_tokens(candidate)
        b = _content_tokens(reference)
        if not a or not b:
            return 0.0
        shared = a & b
        precision = len(shared) / len(a)
        recall = len(shared) / len(b)
        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)


class BertScoreFaithfulness:
    def __init__(self, model_type: str = "microsoft/deberta-xlarge-mnli", lang: str = "en") -> None:
        try:
            from bert_score import BERTScorer
        except ImportError as exc:
            raise ImportError("install the 'explain' extra to use BertScoreFaithfulness") from exc
        self._scorer = BERTScorer(model_type=model_type, lang=lang, rescale_with_baseline=False)

    def semantic_similarity(self, candidate: str, reference: str) -> float:
        _, _, f1 = self._scorer.score([candidate], [reference])
        return float(f1[0])
