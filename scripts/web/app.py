"""Local-only Auto-Local-GPT web UI.

Layout mirrors AutoGPT Platform chrome (sidebar + inset workspace) without
cloud auth, billing, or marketplace publishing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

# Allow `python web/app.py` and `python -m` style launches from scripts/
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agent_runtime import AgentSession  # noqa: E402
from ai_config import AIConfig  # noqa: E402
from config import Config  # noqa: E402
from inference import download_hf_model, get_backend, iter_model_files, probe_backends  # noqa: E402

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


def _serialize_config(ai: AIConfig) -> dict:
    return {
        "ai_name": ai.ai_name,
        "ai_role": ai.ai_role,
        "ai_goals": ai.ai_goals,
    }


def _active_session_state() -> dict:
    if SESSION is None:
        return {
            "active": False,
            "running": False,
            "paused_for_approval": False,
            "events": [],
            "agent": None,
        }
    return {
        "active": True,
        "running": SESSION.running,
        "paused_for_approval": SESSION.paused_for_approval,
        "pending_command": {
            "command": SESSION.pending_command[0] if SESSION.pending_command else None,
            "arguments": SESSION.pending_command[1] if SESSION.pending_command else None,
        },
        "events": SESSION.events[-100:],
        "agent": _serialize_config(SESSION.ai_config),
        "backend": cfg.inference_backend,
    }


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
    return jsonify({"models": files})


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

    ai = AIConfig.load()
    if payload.get("ai_name"):
        ai = AIConfig(
            ai_name=payload.get("ai_name"),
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
    result = SESSION.approve(
        decision=payload.get("decision", "y"),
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
            "memory_backend": cfg.memory_backend,
            "debug": cfg.debug,
        }
    )


@app.post("/api/settings")
def api_settings_post():
    """Update in-memory settings for this process (local-only)."""
    payload = request.get_json(force=True, silent=True) or {}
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
        "memory_backend": "memory_backend",
        "debug": "debug",
    }
    for key, attr in mapping.items():
        if key in payload:
            setattr(cfg, attr, payload[key])
    # Refresh backend singleton with new settings
    get_backend(cfg, refresh=True)
    return api_settings_get()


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
                }
            )
    return jsonify({"files": files})


@app.get("/files/<path:relpath>")
def download_file(relpath: str):
    full = (REPO_ROOT / relpath).resolve()
    if not str(full).startswith(str(REPO_ROOT.resolve())):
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
