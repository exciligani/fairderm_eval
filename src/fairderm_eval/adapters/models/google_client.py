from __future__ import annotations

from pathlib import Path
from typing import Any

from ...domain.entities import Case, ModelResponse
from ..parsing import parse_response
from ._image import media_type


class GoogleDermClient:
    def __init__(self, model: str = "gemini-2.0-pro-exp-02-05", api_key: str | None = None) -> None:
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError("install the 'providers' extra to use GoogleDermClient") from exc
        if api_key is not None:
            genai.configure(api_key=api_key)
        self.name = model
        self._model: Any = genai.GenerativeModel(model)

    def classify(self, case: Case, prompt: str) -> ModelResponse:
        if case.image_path is None:
            raise ValueError(f"case {case.case_id} has no image_path")
        blob = {
            "mime_type": media_type(case.image_path),
            "data": Path(case.image_path).read_bytes(),
        }
        result = self._model.generate_content(
            [prompt, blob],
            generation_config={"temperature": 0.0},
        )
        return parse_response(case.case_id, str(result.text))
