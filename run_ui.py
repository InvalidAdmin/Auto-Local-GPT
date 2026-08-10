#!/usr/bin/env python3
"""Start the Auto-Local-GPT web UI from the repo root."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    os.chdir(ROOT)
    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))

    # Prefer the project venv if the user invoked system python by mistake.
    venv_py = ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if venv_py.exists() and Path(sys.executable).resolve() != venv_py.resolve():
        print(f"Tip: prefer `{venv_py}` so deps match the installer.", file=sys.stderr)

    from web.app import main as run_app

    run_app()


if __name__ == "__main__":
    main()
