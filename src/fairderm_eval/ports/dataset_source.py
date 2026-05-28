from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from ..domain.entities import Case


@runtime_checkable
class DatasetSource(Protocol):
    name: str

    def iter_cases(self) -> Iterator[Case]: ...

    def __len__(self) -> int: ...
