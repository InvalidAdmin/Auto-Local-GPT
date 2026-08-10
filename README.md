# Auto-Local-GPT: An Autonomous Multi-LLM Project

The primary goal of this project is to enable users to easily load their own AI models and run them autonomously in a loop with goals they set, without requiring an API key or an account on some website. The focus is on compatibility with a broad range of AI models and ease of use.

This project should be considered UNSTABLE for the moment. Keep in mind that this project is in its infancy and barely working, and sometimes not at all.

Reasons why this project matters:

- You want to use your own LLM that is pre-trained or fine-tuned on a custom dataset
- You want to use an AI model offline, without being tied to an internet API
- You want to use an LLM that is more task-oriented and less politically correct,
  such as with White Hat or Red Team security testing
- You are bored and have powerful hardware just sitting around.

This project is more geared towards folks with a lot of CPU power, a ridiculous amount of RAM, and a lot of time for the AI model to process.

The minimum recommended hardware for the project is:
- A modern high-end CPU with at least 16 threads
- At least 64GB of RAM

## Install

Python **3.10+** required. From the repo root:

```bash
# macOS / Linux
./install.sh
# or
python3 install.py

# Windows
py -3 install.py
# or
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

What the installer does:

1. Creates a project virtualenv at `.venv/`
2. Installs core deps from `requirements.txt` (enough for the Web UI + LM Studio / Ollama / openai-compat)
3. Copies `.env.template` → `.env` if needed
4. Creates `models/`, `outputs/`, and `auto_gpt_workspace/`
5. Verifies core imports

Optional flags:

```bash
python3 install.py --with-llama      # in-process GGUF via llama-cpp-python (slow build)
python3 install.py --with-optional  # TTS, Docker SDK, Redis, Pinecone, Google search
python3 install.py --dev            # pytest + autopep8
python3 install.py --verify-only    # re-check an existing .venv
```

Dependency files:

| File | Purpose |
|---|---|
| `requirements.txt` | Core runtime (UI + local server backends) |
| `requirements-llama.txt` | Optional llama.cpp / GGUF in-process |
| `requirements-optional.txt` | TTS, Docker, Redis, Pinecone, Google CSE |
| `requirements-dev.txt` | Tests / formatting |

## Local inference backends

Auto-Local-GPT is **local-only**. Cloud chat APIs are not used for inference.

| Backend | `INFERENCE_BACKEND` | Notes |
|---|---|---|
| **llama.cpp** (default) | `llama.cpp` | In-process via `llama-cpp-python`, JSON grammar constrained decoding |
| **Ollama** | `ollama` | Talks to a local Ollama daemon (`format=json`) |
| **LM Studio** | `lm-studio` | OpenAI-compatible server (default `http://localhost:1234/v1`) |
| **OpenAI-compatible** | `openai-compat` | llama.cpp server / llamafile / similar local gateways |

Hugging Face is used **only to download** model weights into `./models` (or a path you choose). Inference still runs on one of the local backends above.

Model discovery also scans LM Studio caches when present (`~/.cache/lm-studio/models`, `~/.lmstudio/models`, etc.).

### Configure `.env`

```bash
# After install.py, edit .env — example for LM Studio:
INFERENCE_BACKEND=lm-studio
LM_STUDIO_BASE_URL=http://localhost:1234/v1
SMART_LLM_MODEL=your-model-id-as-shown-in-lm-studio
FAST_LLM_MODEL=your-model-id-as-shown-in-lm-studio
MEMORY_BACKEND=auto
# Optional local server key (keep in .env only — never commit):
# LOCAL_OPENAI_API_KEY=...
```

### Quick start (local web UI)

The UI follows AutoGPT Platform-style chrome (sidebar + workspace) without cloud auth, billing, or marketplace publishing:

- **New Task** — setup banner, Test chat, run / approve agent actions, progress
- **Agents** — name, role, goals
- **Runs** — saved local run history / resume
- **Models** — probe backends, click **Use** to select a model, HF download
- **Memory** — inspect / clear local memory
- **Files** — preview / delete artifacts under `outputs/`
- **Settings** — local backend knobs, persisted to `.env`

```bash
# Always run from the repo root (paths + .env are CWD-relative)
.venv/bin/python scripts/web/app.py
# or
.venv/bin/python run_ui.py

# open http://127.0.0.1:7860
```

Windows: `.venv\Scripts\python.exe scripts\web\app.py`

### Quick start (CLI)

```bash
.venv/bin/python scripts/main.py
```

## Supported Models

Through **llama.cpp** / GGUF (and Ollama / LM Studio catalogs), including LLaMA-family, Mistral, Vicuna, and other local weights those runtimes support.

## Discussion

Please feel free to share your thoughts and experiences in the [discussion](https://github.com/InvalidAdmin/Auto-Local-GPT/discussions) area.

## Future Plans

1. Keep in step with upstream projects (local features only)
2. Improve prompts for smaller local models
3. Expand GPU / quantization paths
4. Keep the stack free of cloud inference dependencies

## History

2023/4/18 Forked this from [rhohndorf/Auto-Llama-cpp](https://github.com/rhohndorf/Auto-Llama-cpp)

Auto-Local-GPT is a fork of [rhohndorf/Auto-Llama-cpp](https://github.com/rhohndorf/Auto-Llama-cpp), which is a fork of [Significant-Gravitas/Auto-GPT](https://github.com/Significant-Gravitas/Auto-GPT).
