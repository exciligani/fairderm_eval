from __future__ import annotations

from collections.abc import Sequence


class SentenceTransformerResolver:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.55) -> None:
        try:
            from sentence_transformers import SentenceTransformer, util
        except ImportError as exc:
            raise ImportError(
                "install the 'explain' extra to use SentenceTransformerResolver"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._util = util
        self.threshold = threshold

    def matches(self, text: str, anchors: Sequence[str]) -> bool:
        embeddings = self._model.encode([text, *anchors], convert_to_tensor=True)
        scores = self._util.cos_sim(embeddings[0:1], embeddings[1:])
        return bool(float(scores.max()) >= self.threshold)
