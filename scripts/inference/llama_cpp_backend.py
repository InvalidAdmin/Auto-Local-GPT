"""llama.cpp backend via llama-cpp-python (default local engine)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .base import BackendStatus, CompletionRequest, CompletionResult, InferenceBackend
from .model_paths import resolve_model_path


class LlamaCppBackend(InferenceBackend):
    name = "llama.cpp"

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_ctx: int = 2048,
        n_gpu_layers: int = 0,
        grammar_path: str = "./grammars/json.gbnf",
        embedding: bool = True,
    ):
        self.model_path = resolve_model_path(model_path) or model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.grammar_path = grammar_path
        self.embedding = embedding
        self._llm = None
        self._grammar = None

    def _load(self):
        if self._llm is not None:
            return
        if not self.model_path or not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"llama.cpp model not found: {self.model_path}. "
                "Set SMART_LLM_MODEL to a local .gguf path, place files in ./models, "
                "or download via the Models UI / huggingface_hub."
            )
        from llama_cpp import Llama
        from llama_cpp.llama_grammar import LlamaGrammar

        grammar_file = Path(self.grammar_path)
        if grammar_file.exists():
            self._grammar = LlamaGrammar.from_file(str(grammar_file))
        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            embedding=self.embedding,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False,
        )

    def is_available(self) -> BackendStatus:
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return BackendStatus(
                name=self.name,
                available=False,
                detail="llama-cpp-python is not installed",
            )

        path_ok = bool(self.model_path and Path(self.model_path).exists())
        models = [self.model_path] if path_ok else []
        return BackendStatus(
            name=self.name,
            available=path_ok,
            detail=(
                f"model={self.model_path}"
                if path_ok
                else f"missing model path: {self.model_path}"
            ),
            models=models,
            endpoint="in-process",
        )

    def create_chat_completion(self, request: CompletionRequest) -> CompletionResult:
        self._load()
        assert self._llm is not None

        # Prefer chat API when available; fall back to concatenated prompt.
        max_tokens = request.max_tokens or 512
        kwargs = {
            "temperature": request.temperature,
            "max_tokens": max_tokens,
            "stop": request.stop or ["Q:", "### Human:", "</s>"],
        }
        if request.force_json and self._grammar is not None:
            kwargs["grammar"] = self._grammar

        try:
            response = self._llm.create_chat_completion(
                messages=request.messages,
                **kwargs,
            )
            text = response["choices"][0]["message"]["content"]
        except (TypeError, AttributeError, KeyError):
            query = "\n".join(msg.get("content", "") for msg in request.messages)
            response = self._llm(
                query,
                echo=False,
                **kwargs,
            )
            text = response["choices"][0]["text"]

        return CompletionResult(
            text=(text or "").strip(),
            raw=response,
            backend=self.name,
            model=self.model_path or "",
        )

    def embed(self, text: str) -> list[float]:
        self._load()
        assert self._llm is not None
        text = text.replace("\n", " ")
        result = self._llm.embed(text)
        # llama-cpp-python may return nested lists depending on version
        if result and isinstance(result[0], (list, tuple)):
            return list(result[0])
        return list(result)
