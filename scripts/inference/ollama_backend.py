"""Ollama local backend."""

from __future__ import annotations

import json
from typing import Optional
from urllib.parse import urlparse

from .base import BackendStatus, CompletionRequest, CompletionResult, InferenceBackend


class OllamaBackend(InferenceBackend):
    name = "ollama"

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: Optional[str] = None,
        timeout: float = 600.0,
    ):
        self.host = host if "://" in host else f"http://{host}"
        self.model = model
        self.timeout = timeout

    def _client(self):
        import ollama

        parsed = urlparse(self.host)
        host = self.host
        if parsed.scheme and parsed.netloc:
            host = f"{parsed.scheme}://{parsed.netloc}"
        return ollama.Client(host=host, timeout=self.timeout)

    def is_available(self) -> BackendStatus:
        try:
            client = self._client()
            listing = client.list()
        except Exception as exc:  # noqa: BLE001 - availability probe
            return BackendStatus(
                name=self.name,
                available=False,
                detail=str(exc),
                endpoint=self.host,
            )

        models = []
        raw_models = getattr(listing, "models", None)
        if raw_models is None and isinstance(listing, dict):
            raw_models = listing.get("models", [])
        for item in raw_models or []:
            if hasattr(item, "model"):
                models.append(item.model)
            elif hasattr(item, "name"):
                models.append(item.name)
            elif isinstance(item, dict):
                models.append(item.get("model") or item.get("name") or str(item))
            else:
                models.append(str(item))

        available = bool(models) and (
            self.model is None or any(self.model in m for m in models)
        )
        return BackendStatus(
            name=self.name,
            available=available or bool(models),
            detail=f"{len(models)} local model(s)",
            models=models,
            endpoint=self.host,
        )

    def create_chat_completion(self, request: CompletionRequest) -> CompletionResult:
        client = self._client()
        model = request.model or self.model
        if not model:
            status = self.is_available()
            if not status.models:
                raise RuntimeError("No Ollama models available locally")
            model = status.models[0]

        options = {
            "temperature": request.temperature,
        }
        if request.max_tokens:
            options["num_predict"] = request.max_tokens

        response = client.chat(
            model=model,
            messages=request.messages,
            format="json" if request.force_json else None,
            options=options,
        )

        if hasattr(response, "message"):
            message = response.message
            text = getattr(message, "content", "") or ""
        elif isinstance(response, dict):
            text = response.get("message", {}).get("content", "")
        else:
            text = str(response)

        text = (text or "").strip()
        if request.force_json:
            text = _coerce_json_text(text)

        return CompletionResult(
            text=text,
            raw=response,
            backend=self.name,
            model=model,
        )

    def embed(self, text: str) -> list[float]:
        client = self._client()
        model = self.model
        if not model:
            status = self.is_available()
            model = status.models[0] if status.models else None
        if not model:
            raise RuntimeError("No Ollama model configured for embeddings")
        response = client.embeddings(model=model, prompt=text.replace("\n", " "))
        if hasattr(response, "embedding"):
            return list(response.embedding)
        if isinstance(response, dict):
            return list(response.get("embedding") or [])
        raise RuntimeError("Unexpected Ollama embedding response")


def _coerce_json_text(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            snippet = text[start : end + 1]
            try:
                json.loads(snippet)
                return snippet
            except json.JSONDecodeError:
                return text
        return text
