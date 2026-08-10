#!/usr/bin/env python3
"""Bootstrap Auto-Local-GPT: create .venv, install deps, seed .env.

Run from the repository root:

    python3 install.py
    python3 install.py --with-llama --dev
    python3 install.py --verify-only

After install:

    .venv/bin/python scripts/web/app.py
    # open http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
ENV_TEMPLATE = ROOT / ".env.template"
ENV_FILE = ROOT / ".env"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _run(cmd: list[str], *, check: bool = True) -> int:
    print(f"+ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT)
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result.returncode


def ensure_venv(force: bool = False) -> Path:
    py = _venv_python()
    if py.exists() and not force:
        print(f"Using existing virtualenv: {VENV_DIR}")
        return py
    if force and VENV_DIR.exists():
        print(f"Removing {VENV_DIR} …")
        shutil.rmtree(VENV_DIR)
    print(f"Creating virtualenv at {VENV_DIR} …")
    try:
        builder = venv.EnvBuilder(with_pip=True, clear=False)
        builder.create(VENV_DIR)
    except Exception as exc:  # noqa: BLE001
        hint = ""
        if sys.platform.startswith("linux"):
            hint = (
                "\nOn Debian/Ubuntu, install the venv package first:\n"
                "  sudo apt install python3-venv\n"
            )
        raise SystemExit(f"Failed to create virtualenv: {exc}{hint}") from exc
    if not py.exists():
        raise SystemExit(f"Failed to create virtualenv python at {py}")
    return py


def install_requirements(py: Path, args: argparse.Namespace) -> None:
    _run([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])

    req = ROOT / "requirements.txt"
    if args.dev:
        req = ROOT / "requirements-dev.txt"
    _run([str(py), "-m", "pip", "install", "-r", str(req)])

    if args.with_llama:
        llama = ROOT / "requirements-llama.txt"
        print("Installing llama-cpp-python (may take several minutes) …")
        code = _run([str(py), "-m", "pip", "install", "-r", str(llama)], check=False)
        if code != 0:
            print(
                "WARNING: llama-cpp-python failed to install. "
                "LM Studio / Ollama / openai-compat still work without it.",
                file=sys.stderr,
            )

    if args.with_optional:
        optional = ROOT / "requirements-optional.txt"
        code = _run([str(py), "-m", "pip", "install", "-r", str(optional)], check=False)
        if code != 0:
            print(
                "WARNING: some optional packages failed; core UI still works.",
                file=sys.stderr,
            )


def seed_workspace() -> None:
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "auto_gpt_workspace").mkdir(exist_ok=True)
    if not ENV_FILE.exists():
        if ENV_TEMPLATE.exists():
            shutil.copy(ENV_TEMPLATE, ENV_FILE)
            print(f"Created {ENV_FILE} from .env.template — edit before running.")
        else:
            ENV_FILE.write_text("# Auto-Local-GPT local config\n", encoding="utf-8")
            print(f"Created empty {ENV_FILE}")
    else:
        print(f"Keeping existing {ENV_FILE}")


def verify(py: Path) -> None:
    print("Verifying core imports …")
    code = """
import sys
mods = [
    "flask", "dotenv", "yaml", "orjson", "numpy", "requests",
    "openai", "huggingface_hub", "bs4", "tiktoken", "colorama",
]
failed = []
for m in mods:
    try:
        __import__(m)
    except Exception as e:
        failed.append(f"{m}: {e}")
if failed:
    print("FAILED:")
    print("\\n".join(failed))
    sys.exit(1)
print("OK: core packages import cleanly")
# Optional probes
for m, label in [("llama_cpp", "llama.cpp"), ("ollama", "ollama")]:
    try:
        __import__(m)
        print(f"OK: {label} available")
    except Exception:
        print(f"skip: {label} not installed (optional)")
"""
    _run([str(py), "-c", code])


def print_next_steps(py: Path) -> None:
    rel = ".venv\\Scripts\\python.exe" if os.name == "nt" else ".venv/bin/python"
    print(
        f"""
Install complete.

Next:
  1. Edit .env  (set INFERENCE_BACKEND=lm-studio and your model id, or point at a .gguf)
  2. Start the UI from the repo root:
       {rel} scripts/web/app.py
  3. Open http://127.0.0.1:7860

Or use the helper:
       {rel} run_ui.py
"""
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Install Auto-Local-GPT locally")
    p.add_argument("--force-venv", action="store_true", help="Recreate .venv")
    p.add_argument("--with-llama", action="store_true", help="Install llama-cpp-python")
    p.add_argument(
        "--with-optional",
        action="store_true",
        help="Install TTS / Docker / Redis / Pinecone extras",
    )
    p.add_argument("--dev", action="store_true", help="Install pytest / autopep8 too")
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing .venv",
    )
    p.add_argument("--skip-verify", action="store_true", help="Skip import check")
    return p.parse_args()


def main() -> None:
    os.chdir(ROOT)
    args = parse_args()

    if sys.version_info < (3, 10):
        raise SystemExit(f"Python 3.10+ required (found {sys.version})")

    if args.verify_only:
        py = _venv_python()
        if not py.exists():
            raise SystemExit("No .venv found. Run: python3 install.py")
        verify(py)
        return

    py = ensure_venv(force=args.force_venv)
    install_requirements(py, args)
    seed_workspace()
    if not args.skip_verify:
        verify(py)
    print_next_steps(py)


if __name__ == "__main__":
    main()
