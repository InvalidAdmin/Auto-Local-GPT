"""Discover local GGUF/HF model files and download via Hugging Face Hub."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional


MODEL_EXTENSIONS = {".gguf", ".bin", ".ggml", ".safetensors"}


def _home() -> Path:
    return Path.home()


def default_search_roots(extra: Optional[Iterable[str]] = None) -> list[Path]:
    """Return candidate directories for local models.

    Preference order:
    1. Project ./models
    2. Explicit env MODEL_SEARCH_PATHS
    3. LM Studio model caches (if present)
    4. Hugging Face hub cache (for already-downloaded local weights)
    5. Common llama.cpp paths
    """
    roots: list[Path] = []
    project_models = Path.cwd() / "models"
    roots.append(project_models)

    env_paths = os.getenv("MODEL_SEARCH_PATHS", "")
    for part in env_paths.split(os.pathsep):
        part = part.strip()
        if part:
            roots.append(Path(part).expanduser())

    lm_studio_candidates = [
        _home() / ".cache" / "lm-studio" / "models",
        _home() / ".lmstudio" / "models",
        _home() / "Library" / "Application Support" / "LM Studio" / "models",
        Path(os.getenv("LOCALAPPDATA", "")) / "LM-Studio" / "models",
    ]
    for path in lm_studio_candidates:
        if str(path) and path.exists():
            roots.append(path)

    hf_cache = _home() / ".cache" / "huggingface" / "hub"
    if hf_cache.exists():
        roots.append(hf_cache)

    common = [
        _home() / "models",
        _home() / "llama.cpp" / "models",
        Path("/models"),
    ]
    roots.extend(common)

    if extra:
        roots.extend(Path(p).expanduser() for p in extra)

    # de-dupe while preserving order
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root.resolve()) if root.exists() else str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def iter_model_files(roots: Optional[list[Path]] = None) -> list[dict]:
    """Scan roots for local model files suitable for llama.cpp."""
    roots = roots or default_search_roots()
    found: list[dict] = []
    seen: set[str] = set()

    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in MODEL_EXTENSIONS:
                continue
            # Prefer GGUF for llama.cpp; keep others discoverable
            try:
                resolved = str(path.resolve())
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append(
                {
                    "name": path.name,
                    "path": resolved,
                    "size_bytes": path.stat().st_size,
                    "source": _classify_source(path),
                    "format": path.suffix.lower().lstrip("."),
                }
            )

    found.sort(key=lambda item: (item["source"], item["name"].lower()))
    return found


def _classify_source(path: Path) -> str:
    text = str(path).lower()
    if "lm-studio" in text or "lmstudio" in text:
        return "lm-studio"
    if "huggingface" in text or "hf" in text and "hub" in text:
        return "huggingface-cache"
    if str(Path.cwd() / "models") in str(path):
        return "project"
    return "local"


def resolve_model_path(configured: Optional[str]) -> Optional[str]:
    """Resolve a configured model path or name to an existing file."""
    if not configured:
        return None

    candidate = Path(configured).expanduser()
    if candidate.exists() and candidate.is_file():
        return str(candidate.resolve())

    # Treat bare names as a search across known roots
    needle = configured.lower()
    for item in iter_model_files():
        if item["name"].lower() == needle or item["path"].lower().endswith(needle):
            return item["path"]
        if needle in item["name"].lower():
            return item["path"]
    return configured if candidate.exists() else None


def download_hf_model(
    repo_id: str,
    filename: Optional[str] = None,
    revision: Optional[str] = None,
    dest_dir: Optional[str] = None,
) -> str:
    """Download a model from Hugging Face Hub for local inference.

    HF is download-only here — inference stays on llama.cpp / Ollama / LM Studio.
    """
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for model downloads. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    target = Path(dest_dir or (Path.cwd() / "models")).expanduser()
    target.mkdir(parents=True, exist_ok=True)

    if filename:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(target),
        )
        return str(Path(path).resolve())

    path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target / repo_id.replace("/", "__")),
    )
    return str(Path(path).resolve())
