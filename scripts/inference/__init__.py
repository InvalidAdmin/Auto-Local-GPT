"""Local inference factory.

Default engine is llama.cpp. Ollama and LM Studio / OpenAI-compatible local
servers are supported. Hugging Face is download-only (see model_paths).
"""

from __future__ import annotations

from typing import Optional

from .base import BackendStatus, CompletionRequest, CompletionResult, InferenceBackend
from .llama_cpp_backend import LlamaCppBackend
from .model_paths import download_hf_model, iter_model_files, resolve_model_path
from .ollama_backend import OllamaBackend
from .openai_compat_backend import OpenAICompatBackend

_BACKEND: Optional[InferenceBackend] = None


def create_backend(cfg=None) -> InferenceBackend:
    """Create a backend from Config (or env defaults)."""
    if cfg is None:
        from config import Config

        cfg = Config()

    kind = (getattr(cfg, "inference_backend", None) or "llama.cpp").strip().lower()
    model = getattr(cfg, "smart_llm_model", None)

    if kind in {"llama.cpp", "llamacpp", "llama_cpp", "gguf"}:
        return LlamaCppBackend(
            model_path=model,
            n_ctx=int(getattr(cfg, "n_ctx", 2048) or 2048),
            n_gpu_layers=int(getattr(cfg, "gpu_layers", 0) or 0),
            grammar_path=getattr(cfg, "json_grammar_path", "./grammars/json.gbnf"),
            embedding=True,
        )

    if kind in {"ollama"}:
        return OllamaBackend(
            host=getattr(cfg, "ollama_host", "http://localhost:11434"),
            model=getattr(cfg, "ollama_model", None) or model,
        )

    if kind in {"lm-studio", "lmstudio", "lm_studio"}:
        return OpenAICompatBackend(
            base_url=getattr(cfg, "lm_studio_base_url", "http://localhost:1234/v1"),
            api_key=getattr(cfg, "local_openai_api_key", "lm-studio"),
            model=getattr(cfg, "openai_compat_model", None) or model,
            label="lm-studio",
            json_mode=getattr(cfg, "json_mode", "auto"),
        )

    if kind in {"openai-compat", "openai_compatible", "llama.cpp-server", "llamacpp-server"}:
        return OpenAICompatBackend(
            base_url=getattr(cfg, "openai_compat_base_url", "http://localhost:8080/v1"),
            api_key=getattr(cfg, "local_openai_api_key", "local-no-key"),
            model=getattr(cfg, "openai_compat_model", None) or model,
            label="openai-compat",
            json_mode=getattr(cfg, "json_mode", "auto"),
        )

    raise ValueError(
        f"Unknown INFERENCE_BACKEND={kind!r}. "
        "Use llama.cpp, ollama, lm-studio, or openai-compat."
    )


def get_backend(cfg=None, refresh: bool = False) -> InferenceBackend:
    global _BACKEND
    if _BACKEND is None or refresh:
        _BACKEND = create_backend(cfg)
    return _BACKEND


def probe_backends(cfg=None) -> list[BackendStatus]:
    """Probe configured local backends without requiring cloud services."""
    if cfg is None:
        from config import Config

        cfg = Config()

    probes = [
        LlamaCppBackend(
            model_path=getattr(cfg, "smart_llm_model", None),
            n_ctx=int(getattr(cfg, "n_ctx", 2048) or 2048),
            n_gpu_layers=int(getattr(cfg, "gpu_layers", 0) or 0),
            grammar_path=getattr(cfg, "json_grammar_path", "./grammars/json.gbnf"),
        ),
        OllamaBackend(
            host=getattr(cfg, "ollama_host", "http://localhost:11434"),
            model=getattr(cfg, "ollama_model", None),
        ),
        OpenAICompatBackend(
            base_url=getattr(cfg, "lm_studio_base_url", "http://localhost:1234/v1"),
            api_key=getattr(cfg, "local_openai_api_key", "lm-studio"),
            model=getattr(cfg, "openai_compat_model", None)
            or getattr(cfg, "smart_llm_model", None),
            label="lm-studio",
            json_mode=getattr(cfg, "json_mode", "auto"),
        ),
        OpenAICompatBackend(
            base_url=getattr(cfg, "openai_compat_base_url", "http://localhost:8080/v1"),
            api_key=getattr(cfg, "local_openai_api_key", "local-no-key"),
            model=getattr(cfg, "openai_compat_model", None)
            or getattr(cfg, "smart_llm_model", None),
            label="openai-compat",
            json_mode=getattr(cfg, "json_mode", "auto"),
        ),
    ]
    return [backend.is_available() for backend in probes]


__all__ = [
    "BackendStatus",
    "CompletionRequest",
    "CompletionResult",
    "InferenceBackend",
    "create_backend",
    "download_hf_model",
    "get_backend",
    "iter_model_files",
    "probe_backends",
    "resolve_model_path",
]
