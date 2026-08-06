"""Local inference backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class CompletionRequest:
    messages: list[dict[str, str]]
    temperature: float = 0.36
    max_tokens: int = 0
    force_json: bool = True
    stop: Optional[list[str]] = None
    model: Optional[str] = None


@dataclass
class CompletionResult:
    text: str
    raw: Any = None
    backend: str = ""
    model: str = ""


@dataclass
class BackendStatus:
    name: str
    available: bool
    detail: str = ""
    models: list[str] = field(default_factory=list)
    endpoint: str = ""


class InferenceBackend(ABC):
    """Local-only chat + optional embedding backend."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> BackendStatus:
        raise NotImplementedError

    @abstractmethod
    def create_chat_completion(self, request: CompletionRequest) -> CompletionResult:
        raise NotImplementedError

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError(f"{self.name} does not support embeddings")

    def list_models(self) -> list[str]:
        status = self.is_available()
        return status.models
