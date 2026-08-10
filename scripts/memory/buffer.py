"""Simple local memory that does not require embeddings / llama.cpp."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, List, Optional


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]{2,}", (text or "").lower())


class BufferMemory:
    """Recent-buffer + keyword overlap memory for LM Studio-only setups.

    Not a process-wide singleton so tests and multi-workspace use stay isolated;
    state is persisted to disk under ``{memory_index}.buffer.json``.
    """

    def __init__(self, cfg) -> None:
        index = getattr(cfg, "memory_index", "auto-local-gpt") or "auto-local-gpt"
        self.filename = f"{index}.buffer.json"
        self.max_items = int(getattr(cfg, "memory_buffer_size", 200) or 200)
        self.backend_name = "buffer"
        self.data: list[str] = []
        path = Path(self.filename)
        if path.parent and str(path.parent) not in {"", "."}:
            path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self.data = [str(x) for x in loaded]
            except Exception:  # noqa: BLE001
                self.data = []

    def _persist(self) -> None:
        path = Path(self.filename)
        if path.parent and str(path.parent) not in {"", "."}:
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.data[-self.max_items :], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add(self, text: str):
        if not text or "Command Error:" in text:
            return ""
        self.data.append(text)
        if len(self.data) > self.max_items:
            self.data = self.data[-self.max_items :]
        self._persist()
        return text

    def clear(self) -> str:
        self.data = []
        self._persist()
        return "Obliviated"

    def get(self, data: str) -> Optional[List[Any]]:
        return self.get_relevant(data, 1)

    def get_relevant(self, text: str, k: int) -> List[Any]:
        if not self.data:
            return []
        query = Counter(_tokenize(text))
        if not query:
            return list(reversed(self.data[-k:]))

        scored = []
        for idx, item in enumerate(self.data):
            tokens = Counter(_tokenize(item))
            overlap = sum((query & tokens).values())
            scored.append((overlap + idx * 0.001, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:k]]

    def get_stats(self):
        return len(self.data), (len(self.data),)
