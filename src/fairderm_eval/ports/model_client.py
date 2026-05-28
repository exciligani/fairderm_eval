from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..domain.entities import Case, ModelResponse


@runtime_checkable
class ModelClient(Protocol):
    name: str

    def classify(self, case: Case, prompt: str) -> ModelResponse: ...
