"""Local-only Auto-Local-GPT web UI.

Layout mirrors AutoGPT Platform chrome (sidebar + inset workspace) without
cloud auth, billing, or marketplace publishing.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

# Allow `python web/app.py` and `python -m` style launches from scripts/
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agent_runtime import AgentSession  # noqa: E402
from ai_config import AIConfig  # noqa: E402
from config import Config  # noqa: E402
from env_store import upsert_env_values  # noqa: E402
from inference import (  # noqa: E402
    CompletionRequest,
    download_hf_model,
    get_backend,
    iter_model_files,
    probe_backends,
)
from memory import get_memory  # noqa: E402
from setup_status import compute_setup_status  # noqa: E402

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)

cfg = Config()
SESSION: AgentSession | None = None
REPO_ROOT = SCRIPTS_DIR.parent
ARTIFACTS_DIR = REPO_ROOT / "outputs"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
ENV_PATH = Path(os.getenv("ALG_ENV_PATH", REPO_ROOT / ".env"))
TEST_CHAT_OK = False

# Local-only settings that may be persisted to .env
SETTINGS_ENV_KEYS = {
    "inference_backend": "INFERENCE_BACKEND",
    "smart_llm_model": "SMART_LLM_MODEL",
    "fast_llm_model": "FAST_LLM_MODEL",
    "temperature": "TEMPERATURE",
    "gpu_layers": "GPU_LAYERS",
    "n_ctx": "N_CTX",
    "force_json": "FORCE_JSON",
    "ollama_host": "OLLAMA_HOST",
    "ollama_model": "OLLAMA_MODEL",
    "lm_studio_base_url": "LM_STUDIO_BASE_URL",
    "openai_compat_base_url": "OPENAI_COMPAT_BASE_URL",
    "openai_compat_model": "OPENAI_COMPAT_MODEL",
    "local_openai_api_key": "LOCAL_OPENAI_API_KEY",
    "huggingface_api_token": "HUGGINGFACE_API_TOKEN",
    "memory_backend": "MEMORY_BACKEND",
    "debug": "DEBUG",
    "json_grammar_path": "JSON_GRAMMAR_PATH",
}

TEXT_PREVIEW_EXTENSIONS = {
    ".txt",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".py",
    ".csv",
    ".log",
    ".html",
    ".css",
    ".js",
    ".env",
}


def _serialize_config(ai: AIConfig) -> dict:
    return {
        "ai_name": ai.ai_name,
        "ai_role": ai.ai_role,
        "ai_goals": ai.ai_goals,
    }


def _apply_settings(payload: dict, *, persist: bool) -> dict:
    mapping = {
        "inference_backend": "inference_backend",
        "smart_llm_model": "smart_llm_model",
        "fast_llm_model": "fast_llm_model",
        "temperature": "temperature",
        "gpu_layers": "gpu_layers",
        "n_ctx": "n_ctx",
        "force_json": "force_json",
        "ollama_host": "ollama_host",
        "ollama_model": "ollama_model",
        "lm_studio_base_url": "lm_studio_base_url",
        "openai_compat_base_url": "openai_compat_base_url",
        "openai_compat_model": "openai_compat_model",
        "local_openai_api_key": "local_openai_api_key",
        "huggingface_api_token": "huggingface_api_token",
        "memory_backend": "memory_backend",
        "debug": "debug",
        "json_grammar_path": "json_grammar_path",
    }
    changed = {}
    for key, attr in mapping.items():
        if key not in payload:
            continue
        value = payload[key]
        if attr in {"temperature"}:
            value = float(value)
        elif attr in {"gpu_layers", "n_ctx"}:
            value = int(value)
        elif attr in {"force_json", "debug"}:
            value = bool(value)
        setattr(cfg, attr, value)
        changed[attr] = value

    if changed:
        get_backend(cfg, refresh=True)

    persisted = False
    if persist and changed:
        env_updates = {}
        for attr, value in changed.items():
            env_key = SETTINGS_ENV_KEYS.get(attr)
            if not env_key:
                continue
            if isinstance(value, bool):
                env_updates[env_key] = "True" if value else "False"
            else:
                env_updates[env_key] = value
        if env_updates:
            if not ENV_PATH.exists():
                template = REPO_ROOT / ".env.template"
                if template.exists():
                    ENV_PATH.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
                else:
                    ENV_PATH.write_text("", encoding="utf-8")
            upsert_env_values(ENV_PATH, env_updates)
            persisted = True

    return {"changed": changed, "persisted": persisted, "env_path": str(ENV_PATH)}


def _active_session_state() -> dict:
    if SESSION is None:
        return {
            "active": False,
            "running": False,
            "thinking": False,
            "paused_for_approval": False,
            "step_count": 0,
            "elapsed_seconds": 0,
            "events": [],
            "agent": None,
            "backend": cfg.inference_backend,
            "model": cfg.smart_llm_model,
        }
    elapsed = 0.0
    if SESSION.started_at:
        elapsed = max(0.0, time.time() - SESSION.started_at)
    return {
        "active": True,
        "running": SESSION.running,
        "thinking": SESSION.thinking,
        "paused_for_approval": SESSION.paused_for_approval,
        "step_count": SESSION.step_count,
        "elapsed_seconds": round(elapsed, 1),
        "next_action_count": SESSION.next_action_count,
        "pending_command": {
            "command": SESSION.pending_command[0] if SESSION.pending_command else None,
            "arguments": SESSION.pending_command[1] if SESSION.pending_command else None,
        },
        "events": SESSION.events[-100:],
        "agent": _serialize_config(SESSION.ai_config),
        "backend": cfg.inference_backend,
        "model": cfg.smart_llm_model,
    }


def _safe_repo_path(relpath: str) -> Path | None:
    full = (REPO_ROOT / relpath).resolve()
    try:
        full.relative_to(REPO_ROOT.resolve())
    except ValueError:
        return None
    return full


@app.get("/")
def index():
    return render_template("index.html", brand="Auto-Local-GPT")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "ok": True,
            "project": "Auto-Local-GPT",
            "local_only": True,
            "backend": cfg.inference_backend,
        }
    )


@app.get("/api/setup/status")
def api_setup_status():
    status = compute_setup_status(cfg)
    status["test_chat_ok"] = TEST_CHAT_OK
    if TEST_CHAT_OK:
        for step in status["steps"]:
            if step["id"] == "test_chat":
                step["done"] = True
                step["detail"] = "Completed this session"
    return jsonify(status)


@app.post("/api/chat/test")
def api_chat_test():
    global TEST_CHAT_OK
    payload = request.get_json(force=True, silent=True) or {}
    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    setup = compute_setup_status(cfg)
    if not setup["ready"]:
        return (
            jsonify(
                {
                    "error": "Local setup is not ready",
                    "issues": setup["issues"],
                    "next_action": setup["next_action"],
                }
            ),
            409,
        )

    try:
        backend = get_backend(cfg, refresh=True)
        result = backend.create_chat_completion(
            CompletionRequest(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a local assistant. Reply briefly in plain text. "
                            "Do not use JSON."
                        ),
                    },
                    {"role": "user", "content": message},
                ],
                temperature=float(payload.get("temperature", cfg.temperature) or cfg.temperature),
                max_tokens=int(payload.get("max_tokens", 256) or 256),
                force_json=False,
            )
        )
        TEST_CHAT_OK = True
        return jsonify(
            {
                "ok": True,
                "reply": result.text,
                "backend": result.backend or backend.name,
                "model": result.model or cfg.smart_llm_model,
            }
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


@app.get("/api/backends")
def api_backends():
    statuses = probe_backends(cfg)
    return jsonify(
        {
            "active": cfg.inference_backend,
            "backends": [
                {
                    "name": s.name,
                    "available": s.available,
                    "detail": s.detail,
                    "models": s.models,
                    "endpoint": s.endpoint,
                }
                for s in statuses
            ],
        }
    )


@app.get("/api/models")
def api_models():
    files = iter_model_files()
    active = cfg.smart_llm_model
    for item in files:
        item["active"] = bool(
            active
            and (
                item["path"] == active
                or item["name"] == Path(str(active)).name
                or str(active).endswith(item["name"])
            )
        )
    return jsonify({"models": files, "active": active})


@app.post("/api/models/select")
def api_models_select():
    payload = request.get_json(force=True, silent=True) or {}
    path = (payload.get("path") or payload.get("model") or "").strip()
    if not path:
        return jsonify({"error": "path is required"}), 400
    persist = bool(payload.get("persist", True))
    result = _apply_settings({"smart_llm_model": path, "fast_llm_model": path}, persist=persist)
    return jsonify({"ok": True, "smart_llm_model": cfg.smart_llm_model, **result})


@app.post("/api/models/download")
def api_models_download():
    payload = request.get_json(force=True, silent=True) or {}
    repo_id = (payload.get("repo_id") or "").strip()
    filename = (payload.get("filename") or "").strip() or None
    if not repo_id:
        return jsonify({"error": "repo_id is required"}), 400
    try:
        if cfg.huggingface_api_token:
            os.environ.setdefault("HF_TOKEN", cfg.huggingface_api_token)
        path = download_hf_model(repo_id=repo_id, filename=filename)
        return jsonify({"ok": True, "path": path})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


@app.get("/api/agent")
def api_agent_get():
    ai = AIConfig.load()
    return jsonify(_serialize_config(ai))


@app.post("/api/agent")
def api_agent_save():
    payload = request.get_json(force=True, silent=True) or {}
    ai = AIConfig(
        ai_name=payload.get("ai_name") or "Local-GPT",
        ai_role=payload.get("ai_role")
        or "an autonomous local agent that completes goals offline",
        ai_goals=payload.get("ai_goals") or ["Complete the user's local task"],
    )
    ai.save()
    return jsonify(_serialize_config(ai))


@app.get("/api/session")
def api_session():
    return jsonify(_active_session_state())


@app.post("/api/session/start")
def api_session_start():
    global SESSION
    payload = request.get_json(force=True, silent=True) or {}
    if SESSION and SESSION.running:
        return jsonify({"error": "Session already running"}), 409

    setup = compute_setup_status(cfg)
    if not setup["ready"]:
        return (
            jsonify(
                {
                    "error": "Local setup is not ready",
                    "issues": setup["issues"],
                    "next_action": setup["next_action"],
                }
            ),
            409,
        )

    ai = AIConfig.load()
    if payload.get("ai_name") or payload.get("ai_goals"):
        ai = AIConfig(
            ai_name=payload.get("ai_name") or ai.ai_name or "Local-GPT",
            ai_role=payload.get("ai_role") or ai.ai_role,
            ai_goals=payload.get("ai_goals") or ai.ai_goals,
        )
        ai.save()

    continuous = bool(payload.get("continuous", False))
    auto_authorize = bool(payload.get("auto_authorize", False))
    SESSION = AgentSession(
        cfg=cfg,
        ai_config=ai,
        continuous=continuous,
        auto_authorize=auto_authorize,
    )
    SESSION.run_background(max_steps=payload.get("max_steps"))
    return jsonify(_active_session_state())


@app.post("/api/session/approve")
def api_session_approve():
    if SESSION is None:
        return jsonify({"error": "No active session"}), 404
    payload = request.get_json(force=True, silent=True) or {}
    decision = payload.get("decision", "y")
    # Support approve-N from UI: {"decision": "y", "count": 3} or "y -3"
    count = payload.get("count")
    if count is not None and str(decision).lower() in {"y", "yes"}:
        decision = f"y -{int(count)}"
    result = SESSION.approve(
        decision=decision,
        feedback=payload.get("feedback", ""),
    )
    return jsonify({"result": result, "session": _active_session_state()})

@app.post("/api/session/stop")
def api_session_stop():
    if SESSION is None:
        return jsonify({"ok": True})
    SESSION.stop()
    return jsonify(_active_session_state())


@app.get("/api/settings")
def api_settings_get():
    return jsonify(
        {
            "inference_backend": cfg.inference_backend,
            "smart_llm_model": cfg.smart_llm_model,
            "fast_llm_model": cfg.fast_llm_model,
            "temperature": cfg.temperature,
            "gpu_layers": cfg.gpu_layers,
            "n_ctx": cfg.n_ctx,
            "force_json": cfg.force_json,
            "ollama_host": cfg.ollama_host,
            "ollama_model": cfg.ollama_model,
            "lm_studio_base_url": cfg.lm_studio_base_url,
            "openai_compat_base_url": cfg.openai_compat_base_url,
            "openai_compat_model": cfg.openai_compat_model,
            "local_openai_api_key": cfg.local_openai_api_key or "",
            "huggingface_api_token": cfg.huggingface_api_token or "",
            "memory_backend": cfg.memory_backend,
            "debug": cfg.debug,
            "json_grammar_path": cfg.json_grammar_path,
            "env_path": str(ENV_PATH),
            "local_only": True,
        }
    )


@app.post("/api/settings")
def api_settings_post():
    payload = request.get_json(force=True, silent=True) or {}
    persist = bool(payload.get("persist", True))
    result = _apply_settings(payload, persist=persist)
    body = api_settings_get().get_json()
    body.update(result)
    return jsonify(body)


@app.get("/api/memory")
def api_memory():
    memory = get_memory(cfg, init=False)
    items = []
    try:
        texts = getattr(getattr(memory, "data", None), "texts", None)
        if texts is None and hasattr(memory, "get_stats"):
            # Unsupported provider shape — return empty with backend name
            texts = []
        for idx, text in enumerate(texts or []):
            items.append({"index": idx, "text": text})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc), "items": [], "backend": cfg.memory_backend}), 500

    stats = None
    try:
        stats = memory.get_stats()
    except Exception:  # noqa: BLE001
        stats = None
    return jsonify(
        {
            "backend": cfg.memory_backend,
            "count": len(items),
            "stats": stats,
            "items": items[-100:],
        }
    )


@app.post("/api/memory/clear")
def api_memory_clear():
    memory = get_memory(cfg, init=False)
    try:
        message = memory.clear()
        # Persist empty local cache if applicable
        filename = getattr(memory, "filename", None)
        if filename and hasattr(memory, "data"):
            try:
                import orjson
                from memory.local import SAVE_OPTIONS

                with open(filename, "wb") as handle:
                    handle.write(orjson.dumps(memory.data, option=SAVE_OPTIONS))
            except Exception:  # noqa: BLE001
                pass
        return jsonify({"ok": True, "message": message or "cleared"})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


@app.get("/api/files")
def api_files():
    files = []
    for path in ARTIFACTS_DIR.rglob("*"):
        if path.is_file():
            files.append(
                {
                    "name": path.name,
                    "path": str(path.relative_to(REPO_ROOT)),
                    "size_bytes": path.stat().st_size,
                    "previewable": path.suffix.lower() in TEXT_PREVIEW_EXTENSIONS,
                }
            )
    files.sort(key=lambda item: item["path"])
    return jsonify({"files": files})


@app.get("/api/files/preview")
def api_files_preview():
    relpath = (request.args.get("path") or "").strip()
    if not relpath:
        return jsonify({"error": "path is required"}), 400
    full = _safe_repo_path(relpath)
    if full is None or not full.exists() or not full.is_file():
        return jsonify({"error": "file not found"}), 404
    if full.suffix.lower() not in TEXT_PREVIEW_EXTENSIONS:
        return jsonify({"error": "preview not available for this file type"}), 415
    data = full.read_bytes()
    truncated = False
    limit = 100_000
    if len(data) > limit:
        data = data[:limit]
        truncated = True
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    return jsonify(
        {
            "path": relpath,
            "name": full.name,
            "text": text,
            "truncated": truncated,
            "size_bytes": full.stat().st_size,
        }
    )


@app.delete("/api/files")
def api_files_delete():
    payload = request.get_json(force=True, silent=True) or {}
    relpath = (payload.get("path") or "").strip()
    if not relpath:
        return jsonify({"error": "path is required"}), 400
    full = _safe_repo_path(relpath)
    if full is None or not full.exists() or not full.is_file():
        return jsonify({"error": "file not found"}), 404
    # Only allow deletes under outputs/
    try:
        full.relative_to(ARTIFACTS_DIR.resolve())
    except ValueError:
        return jsonify({"error": "can only delete files under outputs/"}), 403
    full.unlink()
    return jsonify({"ok": True})


@app.get("/files/<path:relpath>")
def download_file(relpath: str):
    full = _safe_repo_path(relpath)
    if full is None or not full.exists():
        return jsonify({"error": "invalid path"}), 400
    return send_from_directory(full.parent, full.name)


def create_app() -> Flask:
    return app


def main():
    host = cfg.web_host
    port = cfg.web_port
    print(f"Auto-Local-GPT UI on http://{host}:{port} (local inference only)")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
