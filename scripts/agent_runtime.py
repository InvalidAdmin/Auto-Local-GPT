"""Reusable local agent session used by CLI and web UI."""

from __future__ import annotations

import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import chat
import commands as cmd
from ai_config import AIConfig
from config import Config
from json_parser import fix_and_parse_json
from memory import get_memory

EventCallback = Callable[[dict], None]

JSON_REPAIR_PROMPT = (
    "Your previous reply was not valid command JSON. "
    "Respond with ONE JSON object only (no markdown fences), using this shape: "
    '{"thoughts":{"text":"...","reasoning":"...","plan":"...","criticism":"...","speak":"..."},'
    '"command":{"name":"<command>","args":{}}}. '
    "Pick a command from the COMMANDS list."
)


@dataclass
class AgentSession:
    """Runs the Auto-Local-GPT loop with optional event streaming."""

    cfg: Config
    ai_config: AIConfig
    continuous: bool = False
    auto_authorize: bool = False
    on_event: Optional[EventCallback] = None
    run_id: Optional[str] = None

    full_message_history: list = field(default_factory=list)
    memory: Any = None
    prompt: str = ""
    user_input: str = (
        "Determine which next command to use, and respond using the format specified above:"
    )
    next_action_count: int = 0
    step_count: int = 0
    started_at: Optional[float] = None
    thinking: bool = False
    running: bool = False
    paused_for_approval: bool = False
    pending_command: Optional[tuple[str, Any]] = None
    pending_reply: str = ""
    last_error: Optional[str] = None
    _thread: Optional[threading.Thread] = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _approval: threading.Event = field(default_factory=threading.Event)
    _approval_decision: str = "y"
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.prompt = self.ai_config.construct_full_prompt()
        # Preserve local memory across runs; UI can clear it explicitly.
        self.memory = get_memory(self.cfg, init=False)

    def emit(self, kind: str, **payload):
        event = {
            "type": kind,
            "ts": time.time(),
            "step": self.step_count,
            **payload,
        }
        self.events.append(event)
        # Keep a bounded in-memory log for the UI
        if len(self.events) > 500:
            self.events = self.events[-500:]
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001
                pass

    def parse_thoughts(self, assistant_reply: str) -> dict:
        try:
            parsed = fix_and_parse_json(assistant_reply)
            if isinstance(parsed, str):
                parsed = json.loads(parsed)
            if not isinstance(parsed, dict):
                return {}
            return parsed
        except Exception:  # noqa: BLE001
            return {}

    def _token_limit(self) -> int:
        return int(
            getattr(self.cfg, "smart_token_limit", None)
            or getattr(self.cfg, "fast_token_limit", 2000)
            or 2000
        )

    def _is_bad_command(self, command_name) -> bool:
        if command_name is None:
            return True
        name = str(command_name).strip()
        if not name:
            return True
        return name.lower().startswith("error")

    def step_once(self) -> dict:
        """Execute one think → command → result cycle (or pause for approval)."""
        self.step_count += 1
        self.thinking = True
        self.last_error = None
        self.emit(
            "status",
            message=f"Thinking… (step {self.step_count})",
            phase="thinking",
        )

        max_retries = int(getattr(self.cfg, "agent_max_retries", 2) or 0)
        assistant_reply = ""
        command_name: Any = "Error:"
        arguments: Any = "No reply"
        thoughts: dict = {}

        for attempt in range(max_retries + 1):
            try:
                assistant_reply = chat.chat_with_ai(
                    self.prompt,
                    self.user_input,
                    self.full_message_history,
                    self.memory,
                    self._token_limit(),
                )
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                self.emit(
                    "error",
                    message=f"Inference failed (attempt {attempt + 1}): {exc}",
                )
                if attempt >= max_retries:
                    self.thinking = False
                    return {
                        "status": "error",
                        "error": str(exc),
                        "reply": "",
                    }
                self.user_input = (
                    f"Previous inference call failed ({exc}). "
                    "Reply with valid command JSON only."
                )
                continue
            finally:
                self.thinking = False

            thoughts = self.parse_thoughts(assistant_reply)
            try:
                command_name, arguments = cmd.get_command(assistant_reply)
            except Exception as exc:  # noqa: BLE001
                command_name, arguments = "Error:", str(exc)

            if not self._is_bad_command(command_name):
                break

            if attempt >= max_retries:
                self.last_error = f"{command_name}: {arguments}"
                break

            self.emit(
                "status",
                message=f"Repairing invalid JSON (attempt {attempt + 1}/{max_retries})",
                phase="repair",
            )
            self.full_message_history.append(
                chat.create_chat_message("assistant", assistant_reply or "")
            )
            self.full_message_history.append(
                chat.create_chat_message(
                    "system",
                    f"Parse error: {command_name} {arguments}. {JSON_REPAIR_PROMPT}",
                )
            )
            self.user_input = JSON_REPAIR_PROMPT
            self.thinking = True

        self.emit(
            "assistant_reply",
            reply=assistant_reply,
            thoughts=thoughts,
            phase="thoughts",
        )

        if self._is_bad_command(command_name):
            result = (
                f"Command {command_name} threw the following error: {arguments}. "
                "Respond with valid JSON containing thoughts and command."
            )
            self.memory.add(
                f"Assistant Reply: {assistant_reply}\nResult: {result}\nHuman Feedback: repair"
            )
            self.full_message_history.append(chat.create_chat_message("system", result))
            self.emit("error", message=result)
            self.user_input = JSON_REPAIR_PROMPT
            return {
                "status": "parse_error",
                "command": command_name,
                "arguments": arguments,
                "reply": assistant_reply,
                "result": result,
            }

        self.emit(
            "next_action",
            command=command_name,
            arguments=arguments,
            phase="action",
        )
        needs_approval = (
            not self.continuous
            and not self.auto_authorize
            and self.next_action_count <= 0
            and command_name != "human_feedback"
        )

        if needs_approval:
            self.paused_for_approval = True
            self.pending_command = (command_name, arguments)
            self.pending_reply = assistant_reply
            self.emit(
                "awaiting_approval",
                command=command_name,
                arguments=arguments,
            )
            return {
                "status": "awaiting_approval",
                "command": command_name,
                "arguments": arguments,
                "reply": assistant_reply,
            }

        return self._execute(command_name, arguments, assistant_reply)

    def approve(self, decision: str = "y", feedback: str = ""):
        """Approve, reject, or send feedback for a pending command."""
        if not self.paused_for_approval or not self.pending_command:
            return {"status": "idle"}

        command_name, arguments = self.pending_command
        assistant_reply = self.pending_reply
        self.paused_for_approval = False
        self.pending_command = None
        self.pending_reply = ""

        decision = (decision or "y").strip().lower()
        if decision == "n":
            self.emit("status", message="Stopped by user")
            self.running = False
            self._stop.set()
            return {"status": "stopped"}

        if decision.startswith("y -"):
            try:
                self.next_action_count = abs(int(decision.split(" ")[1]))
            except ValueError:
                self.next_action_count = 0
            decision = "y"

        if decision != "y":
            # Treat as human feedback instead of executing the command
            self.user_input = feedback or decision
            result = f"Human feedback: {self.user_input}"
            self.memory.add(
                f"Assistant Reply: {assistant_reply}\nResult: {result}\nHuman Feedback: {self.user_input}"
            )
            self.full_message_history.append(chat.create_chat_message("system", result))
            self.emit("system", message=result)
            self.user_input = (
                "Determine which next command to use, and respond using the format specified above:"
            )
            return {"status": "feedback_recorded"}

        self.user_input = "GENERATE NEXT COMMAND JSON"
        return self._execute(command_name, arguments, assistant_reply)

    def _execute(self, command_name, arguments, assistant_reply) -> dict:
        if str(command_name).lower().startswith("error"):
            result = f"Command {command_name} threw the following error: {arguments}"
        elif command_name == "task_complete":
            try:
                result = (
                    f"Command {command_name} returned: "
                    f"{cmd.execute_command(command_name, arguments)}"
                )
            except SystemExit:
                result = f"Command task_complete returned: {arguments}"
            self.emit("system", message=result)
            self.running = False
            self._stop.set()
            self.memory.add(
                f"Assistant Reply: {assistant_reply}\nResult: {result}\nHuman Feedback: complete"
            )
            self.full_message_history.append(chat.create_chat_message("system", result))
            return {
                "status": "completed",
                "command": command_name,
                "arguments": arguments,
                "result": result,
            }
        else:
            try:
                result = (
                    f"Command {command_name} returned: "
                    f"{cmd.execute_command(command_name, arguments)}"
                )
            except Exception as exc:  # noqa: BLE001
                result = f"Command {command_name} threw the following error: {exc}"

        if self.next_action_count > 0:
            self.next_action_count -= 1

        memory_to_add = (
            f"Assistant Reply: {assistant_reply}\n"
            f"Result: {result}\n"
            f"Human Feedback: {self.user_input}"
        )
        self.memory.add(memory_to_add)
        self.full_message_history.append(chat.create_chat_message("system", result))
        self.emit("system", message=result)
        self.user_input = (
            "Determine which next command to use, and respond using the format specified above:"
        )
        return {
            "status": "ok",
            "command": command_name,
            "arguments": arguments,
            "result": result,
        }

    def run_background(self, max_steps: Optional[int] = None):
        if self.running:
            return
        self.running = True
        self.started_at = time.time()
        self._stop.clear()
        limit = max_steps
        if limit is None:
            limit = getattr(self.cfg, "agent_max_steps", None)

        def _worker():
            steps = 0
            try:
                while not self._stop.is_set():
                    if limit is not None and steps >= int(limit):
                        self.emit(
                            "status",
                            message=f"Reached max steps ({limit})",
                            phase="idle",
                        )
                        break
                    outcome = self.step_once()
                    steps += 1
                    status = outcome.get("status")
                    if status == "awaiting_approval":
                        while self.paused_for_approval and not self._stop.is_set():
                            time.sleep(0.2)
                        if self._stop.is_set():
                            break
                        continue
                    if status in {"completed", "error"}:
                        break
                    if status == "parse_error":
                        # Retries already exhausted inside step_once.
                        if not self.continuous and self.next_action_count <= 0:
                            break
                        continue
                    if not self.continuous and self.next_action_count <= 0:
                        break
            except Exception as exc:  # noqa: BLE001
                self.emit("error", message=str(exc), traceback=traceback.format_exc())
            finally:
                self.running = False
                self.thinking = False
                self.emit("status", message="Idle", phase="idle")

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.running = False
        self.paused_for_approval = False
        self.emit("status", message="Stopped")

    def snapshot(self) -> dict:
        return {
            "id": self.run_id,
            "title": (self.ai_config.ai_goals or ["untitled"])[0]
            if self.ai_config.ai_goals
            else self.ai_config.ai_name or "untitled",
            "goal": (self.ai_config.ai_goals or [""])[0] if self.ai_config.ai_goals else "",
            "status": (
                "awaiting_approval"
                if self.paused_for_approval
                else ("running" if self.running else "idle")
            ),
            "created_at": self.started_at,
            "step_count": self.step_count,
            "agent": {
                "ai_name": self.ai_config.ai_name,
                "ai_role": self.ai_config.ai_role,
                "ai_goals": self.ai_config.ai_goals,
            },
            "events": self.events[-200:],
            "message_history": self.full_message_history[-100:],
            "backend": getattr(self.cfg, "inference_backend", None),
            "model": getattr(self.cfg, "smart_llm_model", None),
            "last_error": self.last_error,
        }
