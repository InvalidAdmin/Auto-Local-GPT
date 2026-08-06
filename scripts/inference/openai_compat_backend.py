"""OpenAI-compatible local backends (LM Studio, llama.cpp server, etc.)."""

from __future__ import annotations

import json
from typing import Optional

from .base import BackendStatus, CompletionRequest, CompletionResult, InferenceBackend


class OpenAICompatBackend(InferenceBackend):
    name = "openai-compat"

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "local-no-key",
        model: Optional[str] = None,
        timeout: float = 600.0,
        label: str = "lm-studio",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "local-no-key"
        self.model = model
        self.timeout = timeout
        self.label = label
        self.name = label

    def _client(self):
        from openai import OpenAI

        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def is_available(self) -> BackendStatus:
        try:
            client = self._client()
            models = [m.id for m in client.models.list().data]
        except Exception as exc:  # noqa: BLE001
            return BackendStatus(
                name=self.name,
                available=False,
                detail=str(exc),
                endpoint=self.base_url,
            )
        return BackendStatus(
            name=self.name,
            available=True,
            detail=f"{len(models)} model(s) via {self.base_url}",
            models=models,
            endpoint=self.base_url,
        )

    def create_chat_completion(self, request: CompletionRequest) -> CompletionResult:
        client = self._client()
        model = request.model or self.model
        if not model:
            status = self.is_available()
            if not status.models:
                raise RuntimeError(f"No models exposed at {self.base_url}")
            model = status.models[0]

        kwargs = {
            "model": model,
            "messages": request.messages,
            "temperature": request.temperature,
        }
        if request.max_tokens:
            kwargs["max_tokens"] = request.max_tokens
        if request.stop:
            kwargs["stop"] = request.stop

        # Prefer JSON mode when the local server supports it.
        if request.force_json:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = client.chat.completions.create(**kwargs)
        except Exception:
            # Older LM Studio / llama.cpp servers may reject response_format.
            kwargs.pop("response_format", None)
            response = client.chat.completions.create(**kwargs)

        text = (response.choices[0].message.content or "").strip()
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
            raise RuntimeError(f"No embedding model at {self.base_url}")
        response = client.embeddings.create(
            model=model,
            input=text.replace("\n", " "),
        )
        return list(response.data[0].embedding)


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
