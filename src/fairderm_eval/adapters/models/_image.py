from __future__ import annotations

import base64
from pathlib import Path

_MEDIA = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def media_type(path: str) -> str:
    return _MEDIA.get(Path(path).suffix.lower(), "image/jpeg")


def encode_image(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")
