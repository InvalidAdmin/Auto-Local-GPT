"""LM Studio / openai-compat path tests (mocked HTTP — no live server required)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


class ResolveModelIdTests(unittest.TestCase):
    def test_exact_and_fuzzy(self):
        from inference.openai_compat_backend import resolve_model_id

        models = [
            "kat-coder-v2.5-dev-apex-mtp@q5_k_xl",
            "other-model",
        ]
        self.assertEqual(
            resolve_model_id("kat-coder-v2.5-dev-apex-mtp@q5_k_xl", models),
            "kat-coder-v2.5-dev-apex-mtp@q5_k_xl",
        )
        self.assertEqual(
            resolve_model_id("kat-coder-v2.5-dev-apex-mtp", models),
            "kat-coder-v2.5-dev-apex-mtp@q5_k_xl",
        )
        self.assertEqual(resolve_model_id(None, models), models[0])


class CoerceJsonTests(unittest.TestCase):
    def test_strip_markdown_fence(self):
        from inference.openai_compat_backend import coerce_json_text

        fenced = '```json\n{"a": 1}\n```'
        self.assertEqual(json.loads(coerce_json_text(fenced)), {"a": 1})


class FakeChoice:
    def __init__(self, content):
        self.message = type("M", (), {"content": content})()


class FakeResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeModels:
    def __init__(self, ids):
        self.data = [type("M", (), {"id": mid})() for mid in ids]


class FakeCompletions:
    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.behavior(kwargs)


class FakeChat:
    def __init__(self, behavior):
        self.completions = FakeCompletions(behavior)


class FakeClient:
    def __init__(self, model_ids, behavior):
        self.models = type("ModelsAPI", (), {"list": lambda _self: FakeModels(model_ids)})()
        self.chat = FakeChat(behavior)


class OpenAICompatChatTests(unittest.TestCase):
    def test_chat_falls_back_when_response_format_rejected(self):
        from inference.base import CompletionRequest
        from inference.openai_compat_backend import OpenAICompatBackend

        calls = {"n": 0}

        def behavior(kwargs):
            calls["n"] += 1
            if "response_format" in kwargs:
                raise RuntimeError("response_format not supported")
            return FakeResponse(
                json.dumps(
                    {
                        "thoughts": {"text": "ok", "reasoning": "", "plan": "", "criticism": "", "speak": ""},
                        "command": {"name": "write_to_file", "args": {"file": "hi.txt", "text": "hello"}},
                    }
                )
            )

        backend = OpenAICompatBackend(
            base_url="http://localhost:1234/v1",
            model="kat-coder",
            label="lm-studio",
            json_mode="auto",
        )
        fake = FakeClient(["kat-coder@q5_k_xl"], behavior)
        with mock.patch.object(backend, "_client", return_value=fake):
            result = backend.create_chat_completion(
                CompletionRequest(
                    messages=[{"role": "user", "content": "write hi"}],
                    force_json=True,
                )
            )
        self.assertIn("write_to_file", result.text)
        self.assertEqual(result.model, "kat-coder@q5_k_xl")
        self.assertGreaterEqual(calls["n"], 2)

    def test_prompt_json_mode_skips_response_format(self):
        from inference.base import CompletionRequest
        from inference.openai_compat_backend import OpenAICompatBackend

        seen = {}

        def behavior(kwargs):
            seen["kwargs"] = kwargs
            return FakeResponse('{"command":{"name":"do_nothing","args":{}}}')

        backend = OpenAICompatBackend(json_mode="prompt", model="m1")
        fake = FakeClient(["m1"], behavior)
        with mock.patch.object(backend, "_client", return_value=fake):
            backend.create_chat_completion(
                CompletionRequest(
                    messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
                    force_json=True,
                )
            )
        self.assertNotIn("response_format", seen["kwargs"])
        self.assertIn("JSON", seen["kwargs"]["messages"][0]["content"])


class LmStudioSetupStatusTests(unittest.TestCase):
    def test_ready_when_server_has_matching_model(self):
        from inference.base import BackendStatus
        from setup_status import compute_setup_status

        class FakeCfg:
            inference_backend = "lm-studio"
            smart_llm_model = "kat-coder-v2.5-dev-apex-mtp"
            openai_compat_model = "kat-coder-v2.5-dev-apex-mtp@q5_k_xl"
            ollama_model = None
            ollama_host = "http://localhost:11434"
            lm_studio_base_url = "http://localhost:1234/v1"
            openai_compat_base_url = "http://localhost:8080/v1"
            local_openai_api_key = "x"
            n_ctx = 2048
            gpu_layers = 0
            json_grammar_path = "./grammars/json.gbnf"

        with mock.patch("setup_status.probe_backends") as probe:
            probe.return_value = [
                BackendStatus(
                    name="lm-studio",
                    available=True,
                    detail="ok",
                    models=["kat-coder-v2.5-dev-apex-mtp@q5_k_xl"],
                    endpoint="http://localhost:1234/v1",
                )
            ]
            with mock.patch("setup_status.iter_model_files", return_value=[]):
                result = compute_setup_status(FakeCfg())
        self.assertTrue(result["ready"])

    def test_not_ready_when_no_models_loaded(self):
        from inference.base import BackendStatus
        from setup_status import compute_setup_status

        class FakeCfg:
            inference_backend = "lm-studio"
            smart_llm_model = "x"
            openai_compat_model = "x"
            ollama_model = None
            ollama_host = "http://localhost:11434"
            lm_studio_base_url = "http://localhost:1234/v1"
            openai_compat_base_url = "http://localhost:8080/v1"
            local_openai_api_key = "x"
            n_ctx = 2048
            gpu_layers = 0
            json_grammar_path = "./grammars/json.gbnf"

        with mock.patch("setup_status.probe_backends") as probe:
            probe.return_value = [
                BackendStatus(
                    name="lm-studio",
                    available=True,
                    detail="ok",
                    models=[],
                    endpoint="http://localhost:1234/v1",
                )
            ]
            with mock.patch("setup_status.iter_model_files", return_value=[]):
                result = compute_setup_status(FakeCfg())
        self.assertFalse(result["ready"])


class AgentLoopMockE2ETests(unittest.TestCase):
    def test_approve_write_file_with_mocked_chat(self):
        os.environ.setdefault("TEMPERATURE", "0.36")
        os.environ.setdefault("EMBED_DIM", "4096")
        os.environ.setdefault("GPU_LAYERS", "0")
        os.environ["MEMORY_BACKEND"] = "buffer"
        os.environ["EXECUTE_LOCAL_COMMANDS"] = "False"

        from config import Config

        Config._instances = {}

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            workspace.mkdir()
            cfg = Config()
            cfg.workspace_dir = str(workspace)
            cfg.memory_backend = "buffer"
            cfg.memory_index = str(Path(tmp) / "mem")
            cfg.agent_max_retries = 1
            cfg.force_json = True

            from ai_config import AIConfig
            from agent_runtime import AgentSession

            reply = json.dumps(
                {
                    "thoughts": {
                        "text": "write",
                        "reasoning": "r",
                        "plan": "p",
                        "criticism": "c",
                        "speak": "s",
                    },
                    "command": {
                        "name": "write_to_file",
                        "args": {"file": "hello.txt", "text": "from lm studio path"},
                    },
                }
            )

            ai = AIConfig(
                ai_name="Tester",
                ai_role="local coder",
                ai_goals=["Write hello.txt"],
            )
            session = AgentSession(cfg=cfg, ai_config=ai, auto_authorize=False)
            with mock.patch("chat.chat_with_ai", return_value=reply):
                outcome = session.step_once()
            self.assertEqual(outcome["status"], "awaiting_approval")
            self.assertEqual(outcome["command"], "write_to_file")

            result = session.approve("y")
            self.assertEqual(result["status"], "ok")
            written = workspace / "hello.txt"
            self.assertTrue(written.exists())
            self.assertEqual(written.read_text(encoding="utf-8"), "from lm studio path")


class BufferMemoryTests(unittest.TestCase):
    def test_add_and_relevant(self):
        from memory.buffer import BufferMemory

        with tempfile.TemporaryDirectory() as tmp:
            class Cfg:
                memory_index = str(Path(tmp) / "buf")
                memory_buffer_size = 50

            mem = BufferMemory(Cfg())
            mem.add("wrote hello.txt with greeting")
            mem.add("browsed example.com for docs")
            hits = mem.get_relevant("hello greeting file", 1)
            self.assertTrue(hits)
            self.assertIn("hello.txt", hits[0])


class CommandSafetyTests(unittest.TestCase):
    def test_disallowed_command_blocked(self):
        os.environ.setdefault("TEMPERATURE", "0.36")
        os.environ.setdefault("EMBED_DIM", "4096")
        from config import Config
        import commands as cmd

        Config._instances = {}
        cfg = Config()
        cfg.allowed_commands = "write_to_file,read_file,do_nothing,task_complete"
        cfg.execute_local_commands = False
        # commands module caches cfg at import — patch it
        with mock.patch.object(cmd, "cfg", cfg):
            out = cmd.execute_command("google", {"input": "x"})
            self.assertIn("not permitted", out)
            out2 = cmd.execute_command("execute_python_file", {"file": "x.py"})
            self.assertIn("not permitted", out2)

    def test_execute_python_gated(self):
        os.environ.setdefault("TEMPERATURE", "0.36")
        os.environ.setdefault("EMBED_DIM", "4096")
        from config import Config
        import commands as cmd

        Config._instances = {}
        cfg = Config()
        cfg.allowed_commands = "execute_python_file,do_nothing"
        cfg.execute_local_commands = False
        with mock.patch.object(cmd, "cfg", cfg):
            out = cmd.execute_command("execute_python_file", {"file": "x.py"})
            self.assertIn("EXECUTE_LOCAL_COMMANDS", out)


class RunStoreTests(unittest.TestCase):
    def test_save_list_load_delete(self):
        import run_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = run_store.save_run(
                root,
                {
                    "id": "run-1",
                    "title": "demo",
                    "goal": "demo",
                    "status": "idle",
                    "created_at": 1,
                    "step_count": 2,
                    "events": [],
                },
            )
            self.assertTrue(path.exists())
            listed = run_store.list_runs(root)
            self.assertEqual(listed[0]["id"], "run-1")
            loaded = run_store.load_run(root, "run-1")
            self.assertEqual(loaded["title"], "demo")
            self.assertTrue(run_store.delete_run(root, "run-1"))
            self.assertIsNone(run_store.load_run(root, "run-1"))


class AgentRepairTests(unittest.TestCase):
    def test_retries_invalid_json_then_succeeds(self):
        os.environ.setdefault("TEMPERATURE", "0.36")
        os.environ.setdefault("EMBED_DIM", "4096")
        os.environ["MEMORY_BACKEND"] = "buffer"
        from config import Config
        from ai_config import AIConfig
        from agent_runtime import AgentSession

        Config._instances = {}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.memory_backend = "buffer"
            cfg.memory_index = str(Path(tmp) / "mem")
            cfg.agent_max_retries = 2
            cfg.workspace_dir = str(Path(tmp) / "ws")
            Path(cfg.workspace_dir).mkdir()

            good = json.dumps(
                {
                    "thoughts": {
                        "text": "t",
                        "reasoning": "r",
                        "plan": "p",
                        "criticism": "c",
                        "speak": "s",
                    },
                    "command": {"name": "do_nothing", "args": {}},
                }
            )
            replies = ["not json at all", "```still bad```", good]
            ai = AIConfig(ai_name="T", ai_role="r", ai_goals=["g"])
            session = AgentSession(cfg=cfg, ai_config=ai, auto_authorize=True)

            def fake_chat(*_a, **_k):
                return replies.pop(0)

            with mock.patch("chat.chat_with_ai", side_effect=fake_chat):
                outcome = session.step_once()
            self.assertEqual(outcome["status"], "ok")
            self.assertEqual(outcome["command"], "do_nothing")


class MemoryAutoBackendTests(unittest.TestCase):
    def test_auto_buffer_for_lm_studio(self):
        from memory import resolved_memory_backend

        class Cfg:
            memory_backend = "auto"
            inference_backend = "lm-studio"

        self.assertEqual(resolved_memory_backend(Cfg()), "buffer")


class WorkspaceSafetyTests(unittest.TestCase):
    def test_path_escape_blocked(self):
        import file_operations as fo

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            with mock.patch.object(fo, "get_working_directory", return_value=str(ws)):
                out = fo.read_file("../secret.txt")
                self.assertIn("Error", out)


if __name__ == "__main__":
    unittest.main()
