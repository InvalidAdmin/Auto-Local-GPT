# AGENTS.md

## Cursor Cloud specific instructions

Auto-Local-GPT is a **local-only** autonomous LLM agent (a fork of Auto-GPT). It has
two entry points that share the code in `scripts/`:

- **Web UI** (primary surface): `scripts/web/app.py` — Flask app on `http://127.0.0.1:7860`
  (sidebar: New Task / Agents / Runs / Models / Memory / Files / Settings). See `README.md`.
- **CLI agent**: `scripts/main.py` — interactive terminal loop.
- **Helpers**: `install.py` / `install.sh` (deps + `.venv`), `run_ui.py` (launch UI).

Dependencies live in a virtualenv at `.venv`. Bootstrap with:

```bash
python3 install.py          # or ./install.sh
python3 install.py --dev    # also installs pytest / autopep8
```

Always invoke tools with `.venv/bin/python`, `.venv/bin/pytest`, etc.

### Running the apps
- **Run from the repo root** (`/workspace`), e.g. `.venv/bin/python scripts/web/app.py`.
  Running from inside `scripts/` breaks relative paths: the JSON grammar
  (`./grammars/json.gbnf`) and model discovery (`./models`) are resolved against the
  current working directory, and `.env` is loaded from the CWD.
- Config comes from `.env` (copy of `.env.template`; git-ignored). Create it once with
  `cp .env.template .env`.

### Local model is required for real inference (not shipped)
- No model weights are committed. Until a local GGUF exists under `./models` (or an
  Ollama/LM Studio daemon is running), all backends probe as "offline" and starting an
  agent session raises a "model not found" error. The UI's Models tab / `huggingface_hub`
  can download one, e.g. `Qwen/Qwen2.5-0.5B-Instruct-GGUF` → `./models` (small, good for
  smoke tests).
- Point `SMART_LLM_MODEL` and `FAST_LLM_MODEL` in `.env` at the `.gguf` file.
- **`EMBED_DIM` in `.env` must match the model's embedding dimension** or the local
  memory backend crashes with a numpy shape mismatch in `LocalCache.get_relevant`
  (`np.dot` on `(0, EMBED_DIM)` vs the model vector). Qwen2.5-0.5B = `896`; larger
  llama/vicuna models are typically `4096`.

### Tests / lint
- Test runner is `pytest` (install with `python3 install.py --dev`; also listed in
  `requirements-dev.txt`).
- `tests/test_browse_scrape_text.py` imports `scripts.browse`, which does
  `from config import Config`, so it needs both the repo root and `scripts/` on the path:
  `PYTHONPATH=.:scripts .venv/bin/pytest tests/test_browse_scrape_text.py`.
  The other test files add `scripts/` to `sys.path` themselves.
- Two failures in `tests/json_tests.py` are **pre-existing** and unrelated to the
  environment: a trailing-comma auto-fix expectation and a test that relies on a cloud
  "GPT" JSON-fixer that was removed in this local-only fork.
- Lint/format matches CI (`.github/workflows/auto_format.yml`): `autopep8` (aggressive).
  Use `--diff` locally to avoid rewriting files.

### Gotchas
- Running either app **overwrites the tracked `ai_settings.yaml`** with the active agent
  profile and writes a memory JSON file at the repo root (named after `MEMORY_INDEX`, e.g.
  `AutoGpt.json`). Revert/remove these after testing to keep the tree clean.
- "Redis not installed. Skipping import." on startup is a harmless soft-warning; the
  default memory backend is `local`.
