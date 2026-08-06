"""Chat completion helpers for local inference backends."""

from config import Config
from inference import CompletionRequest, get_backend

cfg = Config()


# Back-compat alias used by memory providers. Lazily wraps the active backend.
class _LLMProxy:
    def embed(self, text):
        return get_backend(cfg).embed(text)


llm = _LLMProxy()


def create_chat_completion(
    messages,
    model=None,
    temperature=None,
    max_tokens=0,
    force_json=True,
) -> str:
    """Create a chat completion using the configured local backend."""
    backend = get_backend(cfg)
    request = CompletionRequest(
        messages=messages,
        temperature=cfg.temperature if temperature is None else temperature,
        max_tokens=max_tokens or 0,
        force_json=force_json,
        model=model,
    )
    if cfg.debug:
        print(f"[inference] backend={backend.name} force_json={force_json}")
        query = "\n".join(msg.get("content", "") for msg in messages)
        print(query)

    result = backend.create_chat_completion(request)
    return result.text
