from __future__ import annotations

from ...ports.model_client import ModelClient
from .offline import OfflineDermClient, abstaining_profile, fair_profile

_OPENAI = {"gpt-4o": "gpt-4o-2024-11-20", "gpt-4.1": "gpt-4.1-2025-04-14"}
_ANTHROPIC = {"claude-3.7": "claude-3-7-sonnet-20250219"}
_GOOGLE = {"gemini-2.0-pro": "gemini-2.0-pro-exp-02-05"}
_HF = {
    "llava-med": "microsoft/llava-med-v1.5-mistral-7b",
    "skingpt-4": "KAUST/SkinGPT-4",
    "qwen2.5-vl": "Qwen/Qwen2.5-VL-72B-Instruct",
}


def build_model(model_id: str, seed: int = 0) -> ModelClient:
    if model_id in ("offline", "offline_biased"):
        return OfflineDermClient(name=model_id, seed=seed)
    if model_id == "offline_fair":
        return OfflineDermClient(name=model_id, seed=seed, profile=fair_profile())
    if model_id == "offline_abstain":
        return OfflineDermClient(name=model_id, seed=seed, profile=abstaining_profile())
    if model_id in _OPENAI:
        from .openai_client import OpenAIDermClient

        return OpenAIDermClient(model=_OPENAI[model_id])
    if model_id in _ANTHROPIC:
        from .anthropic_client import AnthropicDermClient

        return AnthropicDermClient(model=_ANTHROPIC[model_id])
    if model_id in _GOOGLE:
        from .google_client import GoogleDermClient

        return GoogleDermClient(model=_GOOGLE[model_id])
    if model_id in _HF:
        from .hf_vlm import HuggingFaceVlmClient

        return HuggingFaceVlmClient(model_id=_HF[model_id])
    raise ValueError(f"unknown model id: {model_id}")
