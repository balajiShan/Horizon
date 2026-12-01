"""Tests for the claude-cli provider, driven through a fake `claude` executable."""

import asyncio
import json
import shlex
import stat
import sys
import textwrap

import pytest
from pydantic import ValidationError

from src.ai.claude_cli import ClaudeCLIClient, EXECUTABLE_ENV, TIMEOUT_ENV
from src.ai.client import ChainedAIClient, _create_chained_client, create_ai_client
from src.ai.errors import AIProviderUnavailableError
from src.ai.tokens import get_usage_snapshot, reset_usage
from src.models import AIConfig, AIProvider

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="fake CLI is a POSIX shebang script"
)

OK_USAGE = {
    "input_tokens": 2,
    "cache_creation_input_tokens": 900,
    "cache_read_input_tokens": 30,
    "output_tokens": 9,
}


def fake_cli(tmp_path, body: str):
    """Create an executable that records its invocation, then runs `body`."""
    record = tmp_path / "record.json"
    impl = tmp_path / "fake_claude.py"
    script = tmp_path / "claude"
    # A shebang can't hold an interpreter path with spaces, so go through sh.
    script.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(impl))} \"$@\"\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    impl.write_text(
        "import json, os, sys, time\n"
        "record = {'argv': sys.argv[1:], 'stdin': sys.stdin.read(), 'cwd': os.getcwd(),\n"
        "          'env': {k: os.environ.get(k) for k in\n"
        "                  ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'KEEP_ME')}}\n"
        f"open({str(record)!r}, 'w').write(json.dumps(record))\n"
        + textwrap.dedent(body)
    )
    return script, record


def make_client(script, model="sonnet"):
    config = AIConfig(provider=AIProvider.CLAUDE_CLI, model=model)
    return ClaudeCLIClient(config, executable=str(script))


def complete(client, system="SYS", user="USER"):
    return asyncio.run(client.complete(system, user, temperature=0, max_tokens=5))


def result_body(**fields):
    payload = {"type": "result", "is_error": False, "result": '{"ok": true}', "usage": OK_USAGE}
    payload.update(fields)
    return f"print(json.dumps({payload!r}))\n"


def failing_body(message, status=None, code=1):
    payload = {"type": "result", "is_error": True, "result": message, "api_error_status": status}
    return f"print(json.dumps({payload!r}))\nsys.exit({code})\n"


def test_success_invocation_and_usage(tmp_path, monkeypatch):
    reset_usage()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-should-not-leak")
    monkeypatch.setenv("KEEP_ME", "yes")
    script, record = fake_cli(tmp_path, result_body())

    text = complete(make_client(script, model="haiku"), system="Be terse.", user="Score this.")

    assert json.loads(text) == {"ok": True}
    call = json.loads(record.read_text())
    argv = call["argv"]
    assert "-p" in argv
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--model") + 1] == "haiku"
    assert argv[argv.index("--system-prompt") + 1] == "Be terse."
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv
    # The (possibly huge) article text travels on stdin, never in argv.
    assert call["stdin"] == "Score this."
    assert "Score this." not in argv
    # API credentials must not reach the CLI or it would bill the API account.
    assert call["env"] == {
        "ANTHROPIC_API_KEY": None, "ANTHROPIC_AUTH_TOKEN": None, "KEEP_ME": "yes",
    }
    assert str(tmp_path) != call["cwd"]

    usage = get_usage_snapshot().per_provider["claude-cli"]
    assert (usage.input_tokens, usage.output_tokens) == (932, 9)


def test_message_array_output_uses_final_result(tmp_path):
    body = (
        "print(json.dumps([{'type': 'system'}, "
        "{'type': 'result', 'is_error': False, 'result': 'final'}]))\n"
    )
    script, _ = fake_cli(tmp_path, body)
    assert complete(make_client(script)) == "final"


@pytest.mark.parametrize("message,status", [
    ("Not logged in · Please run /login", None),
    ("Invalid API key", 401),
])
def test_auth_failures_stop_the_run(tmp_path, message, status):
    script, _ = fake_cli(tmp_path, failing_body(message, status))
    with pytest.raises(AIProviderUnavailableError, match="claude auth login"):
        complete(make_client(script))


def test_usage_limit_stops_the_run(tmp_path):
    script, _ = fake_cli(tmp_path, failing_body("Claude usage limit reached. Resets at 3pm.", 429))
    with pytest.raises(AIProviderUnavailableError, match="usage limit reached"):
        complete(make_client(script))


def test_unknown_model_stops_the_run(tmp_path):
    script, _ = fake_cli(tmp_path, failing_body("There's an issue with the selected model (x).", 404))
    with pytest.raises(AIProviderUnavailableError, match="HTTP 404"):
        complete(make_client(script, model="x"))


def test_plain_rate_limit_is_transient_and_falls_back(tmp_path):
    script, _ = fake_cli(tmp_path, failing_body("Request rejected", 429))
    with pytest.raises(RuntimeError) as exc_info:
        complete(make_client(script))
    assert not isinstance(exc_info.value, AIProviderUnavailableError)
    assert ChainedAIClient._should_fallback(exc_info.value)


def test_empty_result_is_an_error(tmp_path):
    script, _ = fake_cli(tmp_path, result_body(result="   "))
    with pytest.raises(RuntimeError, match="Empty response"):
        complete(make_client(script))


def test_crash_without_json_reports_stderr(tmp_path):
    script, _ = fake_cli(tmp_path, "sys.stderr.write('boom: segfault')\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match="boom: segfault"):
        complete(make_client(script))


def test_non_json_success_output_is_an_error(tmp_path):
    script, _ = fake_cli(tmp_path, "print('plain text, not json')\n")
    with pytest.raises(RuntimeError, match="not valid JSON"):
        complete(make_client(script))


def test_timeout_kills_the_process(tmp_path, monkeypatch):
    monkeypatch.setenv(TIMEOUT_ENV, "0.5")
    marker = tmp_path / "finished"
    script, _ = fake_cli(
        tmp_path, f"time.sleep(5)\nopen({str(marker)!r}, 'w').write('x')\n"
    )
    with pytest.raises(RuntimeError, match="timed out"):
        complete(make_client(script))
    # The child was killed, so it never reached the line after the sleep.
    assert not marker.exists()


def test_missing_executable_is_actionable(monkeypatch):
    monkeypatch.delenv(EXECUTABLE_ENV, raising=False)
    monkeypatch.setenv("PATH", "")
    config = AIConfig(provider=AIProvider.CLAUDE_CLI, model="sonnet")
    with pytest.raises(AIProviderUnavailableError, match="Claude CLI not found"):
        ClaudeCLIClient(config)


def test_factory_builds_cli_client_from_env_path(tmp_path, monkeypatch):
    script, _ = fake_cli(tmp_path, result_body())
    monkeypatch.setenv(EXECUTABLE_ENV, str(script))
    client = create_ai_client(AIConfig(provider="claude-cli", model="opus"))
    assert isinstance(client, ClaudeCLIClient)
    assert complete(client) == '{"ok": true}'


def test_config_needs_no_api_key_env():
    config = AIConfig.model_validate({"provider": "claude-cli", "model": "sonnet"})
    assert config.api_key_env == ""


def test_config_tolerates_leftover_api_key_env():
    # Switching an existing config only needs provider/model edits.
    config = AIConfig(provider="claude-cli", model="sonnet", api_key_env="OPENAI_API_KEY")
    assert config.provider == AIProvider.CLAUDE_CLI


@pytest.mark.parametrize("extra", [
    {"base_url": "https://example.test/v1"},
    {"extra_body": {"thinking": True}},
    {"model": "  "},
])
def test_config_rejects_unsupported_options(extra):
    fields = {"provider": "claude-cli", "model": "sonnet", **extra}
    with pytest.raises(ValidationError):
        AIConfig(**fields)


def test_chain_keeps_configured_model_for_primary_cli(tmp_path):
    config = AIConfig(
        provider=AIProvider.CLAUDE_CLI, model="opus", provider_chain="claude-cli,openai",
    )
    chained = _create_chained_client(config)
    assert [c.provider for c in chained.configs] == [AIProvider.CLAUDE_CLI, AIProvider.OPENAI]
    assert chained.configs[0].model == "opus"
    assert chained.configs[0].api_key_env == ""
    assert chained.configs[1].api_key_env == "OPENAI_API_KEY"
