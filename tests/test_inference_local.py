"""Unit tests for local inference helpers (no model weights required)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from inference.base import CompletionRequest  # noqa: E402
from inference.model_paths import default_search_roots, iter_model_files, resolve_model_path  # noqa: E402
from inference.ollama_backend import _coerce_json_text  # noqa: E402
from inference.openai_compat_backend import OpenAICompatBackend  # noqa: E402


class ModelPathTests(unittest.TestCase):
    def test_discover_gguf_in_temp_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            gguf = models / "toy-model.gguf"
            gguf.write_bytes(b"GGUF")
            found = iter_model_files([models])
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["name"], "toy-model.gguf")
            self.assertEqual(found[0]["format"], "gguf")

    def test_resolve_model_path_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.gguf"
            path.write_bytes(b"x")
            self.assertEqual(resolve_model_path(str(path)), str(path.resolve()))

    def test_default_search_roots_includes_project_models(self):
        roots = default_search_roots()
        self.assertTrue(any(r.name == "models" for r in roots))


class JsonCoerceTests(unittest.TestCase):
    def test_passthrough_valid_json(self):
        payload = '{"thoughts": {"text": "hi"}}'
        self.assertEqual(_coerce_json_text(payload), payload)

    def test_extract_embedded_json(self):
        noisy = 'Sure!\n{"a": 1}\nthanks'
        self.assertEqual(json.loads(_coerce_json_text(noisy)), {"a": 1})


class OpenAICompatConstructionTests(unittest.TestCase):
    def test_backend_name_label(self):
        backend = OpenAICompatBackend(label="lm-studio")
        self.assertEqual(backend.name, "lm-studio")
        req = CompletionRequest(messages=[{"role": "user", "content": "hi"}], force_json=True)
        self.assertTrue(req.force_json)


class ConfigInferenceDefaultsTests(unittest.TestCase):
    def test_defaults(self):
        # Ensure Config can load without a fully populated .env
        os.environ["TEMPERATURE"] = "0.36"
        os.environ["EMBED_DIM"] = "4096"
        os.environ["GPU_LAYERS"] = "0"
        # Isolate from developer .env overrides in the workspace
        os.environ["INFERENCE_BACKEND"] = "llama.cpp"
        from config import Config

        # Reset singleton for a clean read
        Config._instances = {}
        # Force re-read of env by constructing after overrides
        cfg = Config()
        self.assertEqual(cfg.inference_backend, "llama.cpp")
        self.assertTrue(cfg.force_json)
        self.assertEqual(cfg.json_grammar_path, "./grammars/json.gbnf")


if __name__ == "__main__":
    unittest.main()
