"""AI client that runs prompts through the local Claude Code CLI (``claude -p``).

This lets Horizon use a Claude subscription (Pro/Max) for scoring and
summarising instead of a pay-per-token API key. Each ``complete()`` call is one
headless ``claude`` invocation: the user prompt goes in on stdin, the system
prompt replaces Claude Code's default one, every tool is disabled, and nothing
is persisted as a session, so the CLI behaves like a plain text-completion
endpoint.

``temperature`` and ``max_tokens`` have no CLI equivalent and are ignored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional

from .client import AIClient
from .errors import AIProviderUnavailableError
from .tokens import record_usage
from ..models import AIConfig

logger = logging.getLogger(__name__)

EXECUTABLE_ENV = "HORIZON_CLAUDE_CLI"
TIMEOUT_ENV = "HORIZON_CLAUDE_CLI_TIMEOUT"
DEFAULT_TIMEOUT_SEC = 300.0
PROVIDER_NAME = "claude-cli"

# When either of these is set, ``claude -p`` authenticates with it and bills the
# API account instead of using the subscription login. Horizon's ``.env`` often
# holds ANTHROPIC_API_KEY for the other providers, so never hand it to the CLI.
_STRIPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

_LOGIN_HINT = "Run `claude auth login` (or start `claude` and use /login), then retry."
_AUTH_MARKERS = (
    "not logged in",
    "please run /login",
    "invalid api key",
    "oauth token",
    "authentication",
)
_USAGE_LIMIT_MARKERS = (
    "usage limit",
    "hit your limit",
    "limit reached",
    "limit resets",
    "limit will reset",
)
_MAX_DETAIL_CHARS = 300


def resolve_executable(executable: Optional[str] = None) -> Optional[str]:
    """Find the ``claude`` binary: explicit path, ``HORIZON_CLAUDE_CLI``, then PATH."""
    candidate = executable or os.getenv(EXECUTABLE_ENV) or "claude"
    return shutil.which(candidate)


def _timeout_seconds() -> float:
    raw = os.getenv(TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SEC
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", TIMEOUT_ENV, raw)
        return DEFAULT_TIMEOUT_SEC
    return value if value > 0 else DEFAULT_TIMEOUT_SEC


def _clip(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _MAX_DETAIL_CHARS:
        return text
    return text[: _MAX_DETAIL_CHARS - 1] + "…"


def _failure(message: str, status: Optional[int]) -> RuntimeError:
    """Map a CLI error to a terminal (stop the run) or transient (retry/fallback) error."""
    lowered = message.lower()
    detail = _clip(message) or "no error message"
    suffix = f" (HTTP {status})" if status else ""

    if status in (401, 403) or any(marker in lowered for marker in _AUTH_MARKERS):
        return AIProviderUnavailableError(f"Claude CLI is not logged in{suffix}. {_LOGIN_HINT}")
    if any(marker in lowered for marker in _USAGE_LIMIT_MARKERS):
        return AIProviderUnavailableError(f"Claude usage limit reached{suffix}: {detail}")
    if status == 404:
        # Almost always an unknown/unavailable ai.model; every later call would fail too.
        return AIProviderUnavailableError(f"Claude CLI rejected the request{suffix}: {detail}")
    # Includes 429/5xx text so ChainedAIClient can fall back and analyzers can retry.
    return RuntimeError(f"Claude CLI request failed{suffix}: {detail}")


def _find_result(payload: Any) -> Optional[Dict[str, Any]]:
    """``--output-format json`` yields one result object; tolerate a message array."""
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        for entry in reversed(payload):
            if isinstance(entry, dict) and entry.get("type") == "result":
                return entry
    return None


class ClaudeCLIClient(AIClient):
    """Completion client backed by ``claude -p`` and the user's Claude login."""

    def __init__(self, config: AIConfig, *, executable: Optional[str] = None):
        self.config = config
        self.model = config.model
        self.executable = resolve_executable(executable)
        if self.executable is None:
            raise AIProviderUnavailableError(
                "Claude CLI not found. Install Claude Code, make sure `claude` is on "
                f"PATH (or set {EXECUTABLE_ENV} to its full path), and log in with "
                "`claude auth login`."
            )

    def _command(self, system: str) -> List[str]:
        return [
            self.executable,
            "-p",
            "--output-format", "json",
            "--model", self.model,
            "--system-prompt", system,
            "--tools", "",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--strict-mcp-config",
        ]

    @staticmethod
    def _environment() -> Dict[str, str]:
        return {k: v for k, v in os.environ.items() if k not in _STRIPPED_ENV}

    async def complete(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Run one headless ``claude -p`` call and return the model's reply text."""
        timeout = _timeout_seconds()
        proc: Optional[asyncio.subprocess.Process] = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._command(system),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._environment(),
                # A neutral directory keeps project CLAUDE.md files out of the prompt.
                cwd=tempfile.gettempdir(),
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(user.encode("utf-8")), timeout=timeout
            )
        except FileNotFoundError:
            raise AIProviderUnavailableError(
                f"Claude CLI could not be started ({self.executable})."
            ) from None
        except asyncio.TimeoutError:
            raise RuntimeError(f"Claude CLI timed out after {timeout:g}s") from None
        finally:
            # Also covers cancellation, so a stopped run never leaves `claude` behind.
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()

        return self._parse(stdout, stderr, proc.returncode)

    def _parse(self, stdout: bytes, stderr: bytes, returncode: Optional[int]) -> str:
        raw = stdout.decode("utf-8", errors="replace").strip()
        try:
            result = _find_result(json.loads(raw)) if raw else None
        except ValueError:
            result = None

        if result is None:
            if returncode:
                # Crashed before producing a result object; stderr is all there is.
                raise _failure(stderr.decode("utf-8", errors="replace").strip() or raw, None)
            raise RuntimeError("Claude CLI returned output that is not valid JSON")

        text = result.get("result")
        if result.get("is_error") or returncode:
            status = result.get("api_error_status")
            message = text if isinstance(text, str) and text else stderr.decode("utf-8", errors="replace")
            raise _failure(message, status if isinstance(status, int) else None)

        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Empty response from Claude CLI")

        usage = result.get("usage")
        if isinstance(usage, dict):
            # Cached prompt tokens are still input the model processed.
            input_tokens = sum(
                usage.get(key) or 0
                for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            )
            record_usage(
                PROVIDER_NAME,
                input_tokens=input_tokens,
                output_tokens=usage.get("output_tokens") or 0,
            )
        return text
