"""Simple .env read/write helpers for local settings persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping


def _format_value(value) -> str:
    text = "" if value is None else str(value)
    if text == "":
        return ""
    if any(ch in text for ch in ' \t#"\'\\'):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def read_env_file(path: Path | str) -> dict[str, str]:
    path = Path(path)
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values


def upsert_env_values(path: Path | str, updates: Mapping[str, object]) -> Path:
    """Create or update keys in a .env file, preserving comments/unknown keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()

    remaining = {str(k): v for k, v in updates.items()}
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or "=" not in raw:
            out.append(raw)
            continue
        key, _, _ = raw.partition("=")
        key = key.strip()
        if key in remaining:
            out.append(f"{key}={_format_value(remaining.pop(key))}")
        else:
            out.append(raw)

    if out and out[-1].strip() and remaining:
        out.append("")
    for key, value in remaining.items():
        out.append(f"{key}={_format_value(value)}")

    path.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    return path
