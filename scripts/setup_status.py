"""Compute first-run / readiness status for local inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inference import iter_model_files, probe_backends, resolve_model_path


def compute_setup_status(cfg) -> dict[str, Any]:
    backend_name = (getattr(cfg, "inference_backend", None) or "llama.cpp").strip()
    probes = probe_backends(cfg)
    active = next((p for p in probes if p.name == _probe_name(backend_name)), None)
    if active is None and probes:
        # Fall back to first probe with matching family label
        wanted = _probe_name(backend_name)
        active = next((p for p in probes if p.name == wanted), probes[0])

    local_models = iter_model_files()
    model_path = getattr(cfg, "smart_llm_model", None)
    resolved = resolve_model_path(model_path) if model_path else None
    model_exists = bool(resolved and Path(resolved).exists())

    issues: list[str] = []
    steps: list[dict[str, Any]] = []

    backend_ok = bool(active and active.available)
    steps.append(
        {
            "id": "backend",
            "label": f"Local backend ({backend_name})",
            "done": backend_ok,
            "detail": active.detail if active else "not configured",
        }
    )
    if not backend_ok:
        issues.append(
            f"Backend '{backend_name}' is not ready: "
            f"{active.detail if active else 'unavailable'}"
        )

    if backend_name in {"llama.cpp", "llamacpp", "llama_cpp", "gguf"}:
        model_ok = model_exists
        steps.append(
            {
                "id": "model",
                "label": "Local GGUF model selected",
                "done": model_ok,
                "detail": resolved or model_path or "none",
            }
        )
        if not model_ok:
            if local_models:
                issues.append(
                    "Set SMART_LLM_MODEL to one of the discovered local model files "
                    "(Models → Use)."
                )
            else:
                issues.append(
                    "No local model found. Download a GGUF into ./models or point "
                    "SMART_LLM_MODEL at an existing file."
                )
    else:
        # Server-backed backends: availability implies a reachable daemon.
        model_ok = backend_ok
        steps.append(
            {
                "id": "model",
                "label": "Model reachable via local server",
                "done": model_ok,
                "detail": (
                    ", ".join((active.models or [])[:3])
                    if active and active.models
                    else (model_path or "server default")
                ),
            }
        )

    grammar = Path(getattr(cfg, "json_grammar_path", "./grammars/json.gbnf"))
    grammar_ok = grammar.exists() or backend_name != "llama.cpp"
    steps.append(
        {
            "id": "grammar",
            "label": "JSON grammar present",
            "done": grammar_ok,
            "detail": str(grammar),
        }
    )
    if not grammar_ok:
        issues.append(f"Missing JSON grammar at {grammar}")

    steps.append(
        {
            "id": "test_chat",
            "label": "Test chat (recommended before autonomous runs)",
            "done": False,
            "detail": "Use New Task → Test chat",
        }
    )

    ready = backend_ok and model_ok and grammar_ok
    return {
        "ready": ready,
        "backend": backend_name,
        "active_backend": {
            "name": active.name if active else backend_name,
            "available": bool(active and active.available),
            "detail": active.detail if active else "",
            "models": active.models if active else [],
            "endpoint": active.endpoint if active else "",
        },
        "model": {
            "configured": model_path,
            "resolved": resolved,
            "exists": model_exists,
        },
        "discovered_models": len(local_models),
        "issues": issues,
        "steps": steps,
        "next_action": (
            "Run a Test chat, then start an autonomous task."
            if ready
            else (issues[0] if issues else "Complete setup steps.")
        ),
    }


def _probe_name(backend_name: str) -> str:
    kind = backend_name.strip().lower()
    if kind in {"llama.cpp", "llamacpp", "llama_cpp", "gguf"}:
        return "llama.cpp"
    if kind in {"ollama"}:
        return "ollama"
    if kind in {"lm-studio", "lmstudio", "lm_studio"}:
        return "lm-studio"
    if kind in {
        "openai-compat",
        "openai_compatible",
        "llama.cpp-server",
        "llamacpp-server",
    }:
        return "openai-compat"
    return kind
