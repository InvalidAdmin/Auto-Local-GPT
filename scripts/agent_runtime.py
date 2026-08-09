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


@dataclass
class AgentSession:
    """Runs the Auto-Local-GPT loop with optional event streaming."""

    cfg: Config
    ai_config: AIConfig
    continuous: bool = False
    auto_authorize: bool = False
    on_event: Optional[EventCallback] = None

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

    def step_once(self) -> dict:
        """Execute one think → command → result cycle (or pause for approval)."""
        self.step_count += 1
        self.thinking = True
        self.emit(
            "status",
            message=f"Thinking… (step {self.step_count})",
            phase="thinking",
        )
        try:
            assistant_reply = chat.chat_with_ai(
                self.prompt,
                self.user_input,
                self.full_message_history,
                self.memory,
                self.cfg.fast_token_limit,
            )
        finally:
            self.thinking = False

        thoughts = self.parse_thoughts(assistant_reply)
        self.emit(
            "assistant_reply",
            reply=assistant_reply,
            thoughts=thoughts,
            phase="thoughts",
        )

        try:
            command_name, arguments = cmd.get_command(assistant_reply)
        except Exception as exc:  # noqa: BLE001
            command_name, arguments = "error", str(exc)
            self.emit("error", message=str(exc))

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
        def _worker():
            steps = 0
            try:
                while not self._stop.is_set():
                    if max_steps is not None and steps >= max_steps:
                        break
                    outcome = self.step_once()
                    steps += 1
                    if outcome.get("status") == "awaiting_approval":
                        # Wait until approve() is called or stop, then think again.
                        while self.paused_for_approval and not self._stop.is_set():
                            time.sleep(0.2)
                        if self._stop.is_set():
                            break
                        continue
                    # auto-authorize / continuous path (no approval pause)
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
