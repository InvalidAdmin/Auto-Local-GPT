import abc
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value.split()[0])


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value.split()[0])


class Singleton(abc.ABCMeta, type):
    """
    Singleton metaclass for ensuring only one instance of a class.
    """

    _instances = {}

    def __call__(cls, *args, **kwargs):
        """Call method for the singleton metaclass."""
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class AbstractSingleton(abc.ABC, metaclass=Singleton):
    pass


class Config(metaclass=Singleton):
    """
    Configuration class to store the state of bools for different scripts access.
    """

    def __init__(self):
        """Initialize the Config class"""
        self.debug = os.getenv("DEBUG", "True") == "True"
        self.continuous_mode = False
        self.speak_mode = False

        self.ai_settings_file = os.getenv("AI_SETTINGS_FILE", "ai_settings.yaml")
        self.fast_llm_model = os.getenv(
            "FAST_LLM_MODEL", "./models/your_fast_model.gguf"
        )
        self.smart_llm_model = os.getenv(
            "SMART_LLM_MODEL", "./models/your_smart_model.gguf"
        )
        self.fast_token_limit = _env_int("FAST_TOKEN_LIMIT", 1500)
        self.smart_token_limit = _env_int("SMART_TOKEN_LIMIT", 2000)

        # Local inference
        self.inference_backend = os.getenv("INFERENCE_BACKEND", "llama.cpp")
        self.n_ctx = _env_int("N_CTX", 2048)
        self.gpu_layers = _env_int("GPU_LAYERS", 0)
        self.json_grammar_path = os.getenv("JSON_GRAMMAR_PATH", "./grammars/json.gbnf")
        self.force_json = os.getenv("FORCE_JSON", "True") == "True"
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL")
        self.lm_studio_base_url = os.getenv(
            "LM_STUDIO_BASE_URL", "http://localhost:1234/v1"
        )
        self.openai_compat_base_url = os.getenv(
            "OPENAI_COMPAT_BASE_URL", "http://localhost:8080/v1"
        )
        self.openai_compat_model = os.getenv("OPENAI_COMPAT_MODEL")
        self.local_openai_api_key = os.getenv("LOCAL_OPENAI_API_KEY", "local-no-key")
        self.model_search_paths = os.getenv("MODEL_SEARCH_PATHS", "")
        self.json_mode = os.getenv("JSON_MODE", "auto")  # auto|response_format|prompt|off
        self.agent_max_retries = _env_int("AGENT_MAX_RETRIES", 2)
        self.agent_max_steps = _env_int("AGENT_MAX_STEPS", 50)
        self.execute_local_commands = (
            os.getenv("EXECUTE_LOCAL_COMMANDS", "False") == "True"
        )
        self.workspace_dir = os.getenv("WORKSPACE_DIR", "auto_gpt_workspace")
        self.allowed_commands = os.getenv(
            "ALLOWED_COMMANDS",
            "google,browse_website,write_to_file,read_file,append_to_file,"
            "delete_file,search_files,evaluate_code,improve_code,write_tests,"
            "execute_python_file,do_nothing,task_complete,get_text_summary,"
            "get_hyperlinks,memory_add",
        )
        self.memory_buffer_size = _env_int("MEMORY_BUFFER_SIZE", 200)
        self.web_host = os.getenv("WEB_HOST", "127.0.0.1")
        self.web_port = _env_int("WEB_PORT", 7860)

        self.elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY")

        self.use_mac_os_tts = False
        self.use_mac_os_tts = os.getenv("USE_MAC_OS_TTS")

        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        self.custom_search_engine_id = os.getenv("CUSTOM_SEARCH_ENGINE_ID")

        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pinecone_region = os.getenv("PINECONE_ENV")

        self.image_provider = os.getenv("IMAGE_PROVIDER")
        # HF is download-only for local weights; not used for cloud inference.
        self.huggingface_api_token = os.getenv("HUGGINGFACE_API_TOKEN")

        # User agent headers to use when browsing web
        self.user_agent_header = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_4) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/83.0.4103.97 Safari/537.36"
        }
        self.redis_host = os.getenv("REDIS_HOST", "localhost")
        self.redis_port = os.getenv("REDIS_PORT", "6379")
        self.redis_password = os.getenv("REDIS_PASSWORD", "")
        self.wipe_redis_on_start = os.getenv("WIPE_REDIS_ON_START", "True") == "True"
        self.memory_index = os.getenv("MEMORY_INDEX", "auto-local-gpt")
        # local | buffer | auto | redis | pinecone
        # auto picks buffer for server backends (LM Studio/Ollama) and local for llama.cpp
        self.memory_backend = os.getenv("MEMORY_BACKEND", "auto")

        self.EMBED_DIM = _env_int("EMBED_DIM", 4096)
        self.temperature = _env_float("TEMPERATURE", 0.36)

    def allowed_command_set(self) -> set:
        return {part.strip() for part in (self.allowed_commands or "").split(",") if part.strip()}

    def set_ai_settings_file(self, value: str):
        self.ai_settings_file = value

    def set_temperature(self, value: float):
        self.temperature = value

    def set_continuous_mode(self, value: bool):
        """Set the continuous mode value."""
        self.continuous_mode = value

    def set_speak_mode(self, value: bool):
        """Set the speak mode value."""
        self.speak_mode = value

    def set_fast_llm_model(self, value: str):
        """Set the fast LLM model value."""
        self.fast_llm_model = value

    def set_smart_llm_model(self, value: str):
        """Set the smart LLM model value."""
        self.smart_llm_model = value

    def set_fast_token_limit(self, value: int):
        """Set the fast token limit value."""
        self.fast_token_limit = value

    def set_smart_token_limit(self, value: int):
        """Set the smart token limit value."""
        self.smart_token_limit = value

    def set_elevenlabs_api_key(self, value: str):
        """Set the ElevenLabs API key value."""
        self.elevenlabs_api_key = value

    def set_google_api_key(self, value: str):
        """Set the Google API key value."""
        self.google_api_key = value

    def set_custom_search_engine_id(self, value: str):
        """Set the custom search engine id value."""
        self.custom_search_engine_id = value

    def set_pinecone_api_key(self, value: str):
        """Set the Pinecone API key value."""
        self.pinecone_api_key = value

    def set_pinecone_region(self, value: str):
        """Set the Pinecone region value."""
        self.pinecone_region = value

    def set_debug_mode(self, value: bool):
        """Set the debug mode value."""
        self.debug = value

    def set_inference_backend(self, value: str):
        self.inference_backend = value
