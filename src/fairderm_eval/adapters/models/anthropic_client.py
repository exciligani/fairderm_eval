from __future__ import annotations

from typing import Any

from ...domain.entities import Case, ModelResponse
from ..parsing import parse_response
from ._image import encode_image, media_type


class AnthropicDermClient:
    def __init__(
        self,
        model: str = "claude-3-7-sonnet-20250219",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError("install the 'providers' extra to use AnthropicDermClient") from exc
        self.name = model
        self.max_tokens = max_tokens
        self._client: Any = Anthropic(api_key=api_key)

    def classify(self, case: Case, prompt: str) -> ModelResponse:
        if case.image_path is None:
            raise ValueError(f"case {case.case_id} has no image_path")
        message = self._client.messages.create(
            model=self.name,
            max_tokens=self.max_tokens,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type(case.image_path),
                                "data": encode_image(case.image_path),
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return parse_response(case.case_id, text)
