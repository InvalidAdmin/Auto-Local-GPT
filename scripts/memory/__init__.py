from memory.local import LocalCache
from memory.buffer import BufferMemory

try:
    from memory.redismem import RedisMemory
except ImportError:
    print("Redis not installed. Skipping import.")
    RedisMemory = None

try:
    from memory.pinecone import PineconeMemory
except ImportError:
    print("Pinecone not installed. Skipping import.")
    PineconeMemory = None


def resolved_memory_backend(cfg) -> str:
    requested = (getattr(cfg, "memory_backend", None) or "auto").strip().lower()
    if requested != "auto":
        return requested
    kind = (getattr(cfg, "inference_backend", None) or "llama.cpp").strip().lower()
    if kind in {
        "lm-studio",
        "lmstudio",
        "lm_studio",
        "ollama",
        "openai-compat",
        "openai_compatible",
    }:
        return "buffer"
    return "local"


def get_memory(cfg, init=False):
    backend = resolved_memory_backend(cfg)
    memory = None

    if backend == "pinecone":
        if not PineconeMemory:
            print(
                "Error: Pinecone is not installed. Please install pinecone "
                "to use Pinecone as a memory backend."
            )
        else:
            memory = PineconeMemory(cfg)
            if init:
                memory.clear()
    elif backend == "redis":
        if not RedisMemory:
            print(
                "Error: Redis is not installed. Please install redis-py to "
                "use Redis as a memory backend."
            )
        else:
            memory = RedisMemory(cfg)
    elif backend == "buffer":
        memory = BufferMemory(cfg)
        if init:
            memory.clear()

    if memory is None:
        memory = LocalCache(cfg)
        if init:
            memory.clear()
        backend = "local"

    memory.backend_name = backend
    return memory


__all__ = [
    "get_memory",
    "resolved_memory_backend",
    "LocalCache",
    "BufferMemory",
    "RedisMemory",
    "PineconeMemory",
]
