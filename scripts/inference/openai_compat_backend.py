"""OpenAI-compatible local backends (LM Studio, llama.cpp server, etc.)."""

from __future__ import annotations

import json
import re
from typing import Optional

from .base import BackendStatus, CompletionRequest, CompletionResult, InferenceBackend

JSON_HINT = (
    "Respond with a single valid JSON object only. "
    "No markdown fences, no commentary before or after the JSON."
)


def resolve_model_id(configured: Optional[str], available: list[str]) -> Optional[str]:
    """Resolve a configured LM Studio model id against /v1/models listings."""
    if not configured:
        return available[0] if available else None
    if configured in available:
        return configured
    configured_l = configured.lower()
    for mid in available:
        if mid.lower() == configured_l:
            return mid
    # Fuzzy: strip quantization suffix @q5_k_xl etc.
    base = configured.split("@", 1)[0].lower()
    for mid in available:
        mid_l = mid.lower()
        if mid_l.startswith(base) or base in mid_l or mid_l.split("@", 1)[0] == base:
            return mid
    # Substring match on last path segment
    needle = configured_l.replace("\\", "/").split("/")[-1]
    for mid in available:
        if needle and needle in mid.lower():
            return mid
    return configured


class OpenAICompatBackend(InferenceBackend):
    name = "openai-compat"

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "local-no-key",
        model: Optional[str] = None,
        timeout: float = 600.0,
        label: str = "lm-studio",
        json_mode: str = "auto",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "local-no-key"
        self.model = model
        self.timeout = timeout
        self.label = label
        self.name = label
        # auto | response_format | prompt | off
        self.json_mode = (json_mode or "auto").strip().lower()

    def _client(self):
        from openai import OpenAI

        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def list_model_ids(self) -> list[str]:
        client = self._client()
        return [m.id for m in client.models.list().data]

    def is_available(self) -> BackendStatus:
        try:
            models = self.list_model_ids()
        except Exception as exc:  # noqa: BLE001
            return BackendStatus(
                name=self.name,
                available=False,
                detail=str(exc),
                endpoint=self.base_url,
            )
        resolved = resolve_model_id(self.model, models)
        detail = f"{len(models)} model(s) via {self.base_url}"
        if self.model:
            detail += f"; configured={self.model}; resolved={resolved}"
        return BackendStatus(
            name=self.name,
            available=True,
            detail=detail,
            models=models,
            endpoint=self.base_url,
        )

    def create_chat_completion(self, request: CompletionRequest) -> CompletionResult:
        client = self._client()
        try:
            available = self.list_model_ids()
        except Exception:  # noqa: BLE001
            available = []
        model = resolve_model_id(request.model or self.model, available)
        if not model:
            raise RuntimeError(f"No models exposed at {self.base_url}")

        messages = list(request.messages)
        use_response_format = False
        use_prompt_hint = False
        if request.force_json:
            if self.json_mode in {"auto", "response_format"}:
                use_response_format = True
            if self.json_mode in {"auto", "prompt"}:
                use_prompt_hint = True
            if self.json_mode == "off":
                use_response_format = False
                use_prompt_hint = False

        if use_prompt_hint:
            messages = _with_json_hint(messages)

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature,
        }
        if request.max_tokens:
            kwargs["max_tokens"] = request.max_tokens
        if request.stop:
            kwargs["stop"] = request.stop
        if use_response_format:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as first_exc:  # noqa: BLE001
            if "response_format" in kwargs:
                kwargs.pop("response_format", None)
                if not use_prompt_hint:
                    kwargs["messages"] = _with_json_hint(messages)
                try:
                    response = client.chat.completions.create(**kwargs)
                except Exception as second_exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"{self.name} chat failed after JSON-mode fallback: {second_exc}"
                    ) from second_exc
            else:
                raise RuntimeError(f"{self.name} chat failed: {first_exc}") from first_exc

        text = (response.choices[0].message.content or "").strip()
        if request.force_json:
            text = coerce_json_text(text)

        return CompletionResult(
            text=text,
            raw=response,
            backend=self.name,
            model=model,
        )

    def embed(self, text: str) -> list[float]:
        client = self._client()
        try:
            available = self.list_model_ids()
        except Exception:  # noqa: BLE001
            available = []
        model = resolve_model_id(self.model, available)
        if not model:
            raise RuntimeError(f"No embedding model at {self.base_url}")
        try:
            response = client.embeddings.create(
                model=model,
                input=text.replace("\n", " "),
            )
            return list(response.data[0].embedding)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"{self.name} embeddings failed for model {model}: {exc}"
            ) from exc


def _with_json_hint(messages: list[dict]) -> list[dict]:
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{out[0].get('content', '')}\n\n{JSON_HINT}".strip()
    else:
        out.insert(0, {"role": "system", "content": JSON_HINT})
    return out


def coerce_json_text(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    # Strip markdown fences if present
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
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


# Back-compat alias used by older imports/tests
_coerce_json_text = coerce_json_text
