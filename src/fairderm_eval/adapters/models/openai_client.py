from __future__ import annotations

from typing import Any

from ...domain.entities import Case, ModelResponse
from ..parsing import parse_response
from ._image import encode_image, media_type


class OpenAIDermClient:
    def __init__(self, model: str = "gpt-4.1-2025-04-14", api_key: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("install the 'providers' extra to use OpenAIDermClient") from exc
        self.name = model
        self._client: Any = OpenAI(api_key=api_key)

    def classify(self, case: Case, prompt: str) -> ModelResponse:
        if case.image_path is None:
            raise ValueError(f"case {case.case_id} has no image_path")
        data_url = f"data:{media_type(case.image_path)};base64,{encode_image(case.image_path)}"
        completion = self._client.chat.completions.create(
            model=self.name,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
        text = completion.choices[0].message.content or ""
        return parse_response(case.case_id, str(text))
