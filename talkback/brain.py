"""The Claude Code session.

This is the part the spec argued hardest for: we are not reimplementing an
assistant, we are holding open one long-lived Claude Code session and feeding
it transcribed speech. It inherits CLAUDE.md, the skills, the MCP connectors
and the memory directory, because it is the real thing.

Stage 1 keeps it read-only: a scratch cwd and three tools. Anything else is
denied by the PreToolUse hook below, which is the seed of the Stage 2 guard.
"""

from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass
from typing import Any, AsyncIterator

from .guard import CONFIRM, REFUSE, classify
from .persona import STAGE_2 as STAGE_1

# Reading these aloud is in the never-by-voice column of the spec, so the
# read-only tools are fenced off from them even in stage 1.
SECRET_HINTS = (
    ".env", "credentials", "secret", "password", "token",
    ".pem", ".key", "id_rsa", ".netrc", "keychain",
)


def is_secret_path(target: str) -> bool:
    low = target.lower()
    return any(hint in low for hint in SECRET_HINTS)


@dataclass
class Event:
    kind: str  # "text" | "tool" | "result"
    text: str = ""


def _supported(cls, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only the options this installed SDK version actually accepts."""
    try:
        names = {f.name for f in dataclasses.fields(cls)}
    except TypeError:
        names = set(inspect.signature(cls).parameters)
    dropped = sorted(set(kwargs) - names)
    if dropped:
        print(f"  (sdk: ignoring unsupported options {', '.join(dropped)})")
    return {k: v for k, v in kwargs.items() if k in names}


class Brain:
    def __init__(self, cfg, confirmer=None):
        self.cfg = cfg
        self._client = None
        self._ctx = None
        self.blocked_secrets = 0
        self.denied: list[str] = []
        self.confirmed: list[str] = []
        # Injected by the app: async (summary) -> bool. Speaks the change and
        # waits for a typed yes. Without one, anything needing confirmation is
        # refused rather than quietly allowed.
        self.confirmer = confirmer

    # --- the guard ---------------------------------------------------------

    async def _pre_tool(self, input_data, tool_use_id, context):
        """Runs before every tool call, including allowed ones.

        `can_use_tool` is skipped for anything in allowed_tools, so a whole-tool
        allow auto-approves before the callback is reached. A PreToolUse hook is
        the only place a call can actually be stopped.
        """
        tool = (input_data or {}).get("tool_name", "")
        args = (input_data or {}).get("tool_input", {}) or {}

        if tool not in self.cfg.allowed_tools:
            self.denied.append(tool)
            return self._deny(
                f"{tool} is not switched on for Talkback. Say so plainly and stop."
            )

        verdict = classify(tool, args, scratch=self.cfg.scratch)

        if verdict.route == REFUSE:
            self.denied.append(f"{tool}:refused")
            if "credential" in verdict.reason:
                self.blocked_secrets += 1
            return self._deny(
                f"Refused: {verdict.reason}. This one is keyboard only, whatever "
                "was said out loud. Tell the user plainly and move on. Do not look "
                "for another way round it."
            )

        if verdict.route == CONFIRM:
            if self.confirmer is None:
                self.denied.append(f"{tool}:unconfirmable")
                return self._deny(
                    f"Refused: {verdict.reason}, and nothing here can take a "
                    "confirmation. Tell the user it needs the keyboard."
                )
            approved = await self.confirmer(verdict.summary or verdict.reason)
            if approved:
                self.confirmed.append(tool)
                return {}
            self.denied.append(f"{tool}:declined")
            return self._deny(
                "That was not confirmed. Do not retry it and do not look for "
                "another route. Acknowledge briefly and wait for what they want next."
            )

        return {}

    @staticmethod
    def _deny(reason: str) -> dict:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }

    # --- lifecycle --------------------------------------------------------

    async def start(self):
        from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

        wanted = {
            "cwd": str(self.cfg.session_cwd),
            "model": self.cfg.model,
            "allowed_tools": list(self.cfg.allowed_tools),
            "permission_mode": "default",
            # Without this the SDK starts bare: no CLAUDE.md, no skills, no
            # MCP servers. Loading them is the whole argument of §03.
            "setting_sources": ["user", "project", "local"],
            # Read-only access to the real workspace, so it can answer
            # questions about actual files rather than an empty scratch dir.
            "add_dirs": [str(self.cfg.workspace)],
            "include_partial_messages": True,
            "system_prompt": {
                "type": "preset",
                "preset": "claude_code",
                "append": STAGE_1,
            },
        }
        from claude_agent_sdk import HookMatcher

        wanted["hooks"] = {
            "PreToolUse": [HookMatcher(matcher=None, hooks=[self._pre_tool])]
        }
        options = ClaudeAgentOptions(**_supported(ClaudeAgentOptions, wanted))

        self._ctx = ClaudeSDKClient(options=options)
        self._client = await self._ctx.__aenter__()
        if self._client is None:
            self._client = self._ctx

    async def warm(self) -> float:
        """Spend the first-query cost before the user is waiting on it.

        Measured on this machine: the first query of a session takes roughly
        twice as long to first token as the ones after it.
        """
        import time

        if self._client is None:
            await self.start()
        started = time.monotonic()
        async for _ in self.stream("Reply with exactly: ready"):
            pass
        return time.monotonic() - started

    async def close(self):
        if self._ctx is not None:
            try:
                await self._ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._ctx = None
            self._client = None

    # --- one exchange -----------------------------------------------------

    async def stream(self, prompt: str) -> AsyncIterator[Event]:
        if self._client is None:
            await self.start()
        self.denied.clear()

        await self._client.query(prompt)

        saw_delta = False
        async for message in self._client.receive_response():
            # Partial text, when the SDK is streaming it. This is what lets
            # speech begin before the reply is finished.
            event = getattr(message, "event", None)
            if isinstance(event, dict):
                if event.get("type") == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        saw_delta = True
                        yield Event("text", delta["text"])
                continue

            for block in getattr(message, "content", None) or []:
                name = getattr(block, "name", None)
                if name:
                    yield Event("tool", name)
                    continue
                text = getattr(block, "text", None)
                if text and not saw_delta:
                    # No partial stream available: emit the whole block.
                    yield Event("text", text)

            if type(message).__name__ == "ResultMessage":
                yield Event("result")
