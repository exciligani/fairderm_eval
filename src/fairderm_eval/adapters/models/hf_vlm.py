from __future__ import annotations

from typing import Any

from ...domain.entities import Case, ModelResponse
from ..parsing import parse_response


class HuggingFaceVlmClient:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        max_new_tokens: int = 512,
    ) -> None:
        try:
            import transformers
            from PIL import Image
        except ImportError as exc:
            raise ImportError("install the 'providers' extra to use HuggingFaceVlmClient") from exc
        hf: Any = transformers
        self.name = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._image: Any = Image
        self._processor: Any = hf.AutoProcessor.from_pretrained(model_id)
        self._model: Any = hf.AutoModelForVision2Seq.from_pretrained(model_id).to(device)

    def classify(self, case: Case, prompt: str) -> ModelResponse:
        if case.image_path is None:
            raise ValueError(f"case {case.case_id} has no image_path")
        image = self._image.open(case.image_path).convert("RGB")
        inputs = self._processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        generated = self._model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
        )
        text = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        return parse_response(case.case_id, str(text))
