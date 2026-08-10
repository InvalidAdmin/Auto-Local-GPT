"""Compute first-run / readiness status for local inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inference import iter_model_files, probe_backends, resolve_model_path
from inference.openai_compat_backend import resolve_model_id


def compute_setup_status(cfg) -> dict[str, Any]:
    backend_name = (getattr(cfg, "inference_backend", None) or "llama.cpp").strip()
    probes = probe_backends(cfg)
    active = next((p for p in probes if p.name == _probe_name(backend_name)), None)
    if active is None and probes:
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

    kind = backend_name.strip().lower()
    if kind in {"llama.cpp", "llamacpp", "llama_cpp", "gguf"}:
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
        # Server-backed backends: require reachable daemon + loadable model id.
        server_models = list((active.models if active else None) or [])
        configured = (
            getattr(cfg, "openai_compat_model", None)
            or model_path
            or getattr(cfg, "ollama_model", None)
        )
        resolved_id = resolve_model_id(configured, server_models) if server_models else configured
        if not backend_ok:
            model_ok = False
            detail = "server unavailable"
        elif not server_models:
            model_ok = False
            detail = "no models loaded on server"
            issues.append(
                f"{backend_name} is reachable but has no loaded models. "
                "Load a model in LM Studio / Ollama first."
            )
        elif configured and resolved_id not in server_models:
            # resolve_model_id may return configured even when unmatched
            fuzzy = resolve_model_id(configured, server_models)
            model_ok = fuzzy in server_models
            detail = f"configured={configured}; resolved={fuzzy}"
            if not model_ok:
                issues.append(
                    f"Configured model '{configured}' not found on {backend_name}. "
                    f"Available: {', '.join(server_models[:5])}"
                )
        else:
            model_ok = True
            detail = (
                f"resolved={resolved_id}"
                if resolved_id
                else ", ".join(server_models[:3])
            )

        steps.append(
            {
                "id": "model",
                "label": "Model reachable via local server",
                "done": model_ok,
                "detail": detail,
            }
        )

    grammar = Path(getattr(cfg, "json_grammar_path", "./grammars/json.gbnf"))
    grammar_ok = grammar.exists() or kind not in {
        "llama.cpp",
        "llamacpp",
        "llama_cpp",
        "gguf",
    }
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
