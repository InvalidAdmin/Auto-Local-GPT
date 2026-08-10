"""Tests for setup readiness, env persistence, and local-only web APIs."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


class EnvStoreTests(unittest.TestCase):
    def test_upsert_and_read_env_values(self):
        from env_store import read_env_file, upsert_env_values

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("FOO=1\n# comment\nBAR=old\n", encoding="utf-8")
            upsert_env_values(path, {"BAR": "new", "BAZ": "3", "QUOTE": "a b"})
            text = path.read_text(encoding="utf-8")
            self.assertIn("BAR=new", text)
            self.assertIn("BAZ=3", text)
            self.assertIn('QUOTE="a b"', text)
            self.assertIn("FOO=1", text)
            values = read_env_file(path)
            self.assertEqual(values["BAR"], "new")
            self.assertEqual(values["BAZ"], "3")


class SetupStatusTests(unittest.TestCase):
    def test_not_ready_without_model(self):
        from inference.base import BackendStatus
        from setup_status import compute_setup_status

        class FakeCfg:
            inference_backend = "llama.cpp"
            smart_llm_model = "./models/missing.gguf"
            ollama_host = "http://localhost:11434"
            ollama_model = None
            lm_studio_base_url = "http://localhost:1234/v1"
            openai_compat_base_url = "http://localhost:8080/v1"
            openai_compat_model = None
            local_openai_api_key = "x"
            n_ctx = 2048
            gpu_layers = 0
            json_grammar_path = "./grammars/json.gbnf"

        with mock.patch("setup_status.probe_backends") as probe:
            probe.return_value = [
                BackendStatus(
                    name="llama.cpp",
                    available=False,
                    detail="missing model path: ./models/missing.gguf",
                    models=[],
                    endpoint="in-process",
                )
            ]
            with mock.patch("setup_status.iter_model_files", return_value=[]):
                result = compute_setup_status(FakeCfg())
            self.assertFalse(result["ready"])
            self.assertTrue(any("model" in i.lower() for i in result["issues"]))

class WebApiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("TEMPERATURE", "0.36")
        os.environ.setdefault("EMBED_DIM", "4096")
        os.environ.setdefault("GPU_LAYERS", "0")
        os.environ.setdefault("MEMORY_BACKEND", "local")
        from config import Config

        Config._instances = {}

    def setUp(self):
        from config import Config

        Config._instances = {}
        from web.app import app

        self.app = app
        self.client = app.test_client()

    def test_setup_status_endpoint(self):
        res = self.client.get("/api/setup/status")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("ready", data)
        self.assertIn("issues", data)
        self.assertIn("steps", data)

    def test_chat_test_requires_message(self):
        res = self.client.post("/api/chat/test", json={})
        self.assertEqual(res.status_code, 400)

    def test_settings_persist_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("INFERENCE_BACKEND=llama.cpp\n", encoding="utf-8")
            with mock.patch("web.app.ENV_PATH", env_path):
                res = self.client.post(
                    "/api/settings",
                    json={
                        "inference_backend": "ollama",
                        "persist": True,
                        "temperature": 0.5,
                        "local_openai_api_key": "secret-local-key",
                    },
                )
                self.assertEqual(res.status_code, 200)
                text = env_path.read_text(encoding="utf-8")
                self.assertIn("INFERENCE_BACKEND=ollama", text)
                self.assertIn("TEMPERATURE=0.5", text)
                self.assertIn("LOCAL_OPENAI_API_KEY=secret-local-key", text)
                get_res = self.client.get("/api/settings")
                self.assertEqual(get_res.status_code, 200)
                self.assertEqual(
                    get_res.get_json().get("local_openai_api_key"), "secret-local-key"
                )

    def test_memory_list_and_clear(self):
        res = self.client.get("/api/memory")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("items", data)
        res = self.client.post("/api/memory/clear", json={})
        self.assertEqual(res.status_code, 200)

    def test_file_preview_missing(self):
        res = self.client.get("/api/files/preview?path=outputs/does-not-exist.txt")
        self.assertEqual(res.status_code, 404)

    def test_runs_list_endpoint(self):
        res = self.client.get("/api/runs")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("runs", data)
        self.assertIsInstance(data["runs"], list)

    def test_settings_includes_safety_fields(self):
        res = self.client.get("/api/settings")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("json_mode", data)
        self.assertIn("execute_local_commands", data)
        self.assertIn("workspace_dir", data)
        self.assertIn("memory_backend_resolved", data)


if __name__ == "__main__":
    unittest.main()
