"""Persist and resume local agent runs."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional


def runs_dir(repo_root: Path) -> Path:
    path = repo_root / "outputs" / "runs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def save_run(repo_root: Path, run: dict[str, Any]) -> Path:
    run_id = run.get("id") or new_run_id()
    run["id"] = run_id
    run["updated_at"] = time.time()
    path = runs_dir(repo_root) / f"{run_id}.json"
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def list_runs(repo_root: Path, limit: int = 50) -> list[dict[str, Any]]:
    items = []
    for path in sorted(runs_dir(repo_root).glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append(
                {
                    "id": data.get("id") or path.stem,
                    "title": data.get("title") or data.get("goal") or path.stem,
                    "status": data.get("status", "unknown"),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "step_count": data.get("step_count", 0),
                    "agent": data.get("agent"),
                    "path": str(path),
                }
            )
        except Exception:  # noqa: BLE001
            continue
        if len(items) >= limit:
            break
    return items


def load_run(repo_root: Path, run_id: str) -> Optional[dict[str, Any]]:
    path = runs_dir(repo_root) / f"{run_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def delete_run(repo_root: Path, run_id: str) -> bool:
    path = runs_dir(repo_root) / f"{run_id}.json"
    if not path.exists():
        return False
    path.unlink()
    return True
