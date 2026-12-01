"""The settings-UI provider chooser: option data, config patching, and its HTTP routes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ai.errors import AIProviderUnavailableError
from src.ai.provider_options import choose_provider, env_status, provider_options
from src.models import AIProvider, Config
from src.pick import PickService
from src.storage.manager import _expand_env_vars

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "config.example.json"
HEADERS = {"X-Horizon-UI": "1"}


def example_config_text(**ai_overrides) -> str:
    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    config["ai"].update(ai_overrides)
    return json.dumps(config)


def example_config(**ai_overrides) -> Config:
    return Config.model_validate(_expand_env_vars(json.loads(example_config_text(**ai_overrides))))


# ---- choose_provider ------------------------------------------------------------------------

def test_switching_to_claude_cli_drops_key_and_provider_specific_settings():
    current = {
        "provider": "openai", "model": "gpt-4", "api_key_env": "OPENAI_API_KEY",
        "base_url": "https://proxy.example/v1", "extra_body": {"x": 1}, "temperature": 0.3,
    }
    patched = choose_provider(current, "claude-cli", "sonnet")
    assert patched["provider"] == "claude-cli" and patched["model"] == "sonnet"
    assert patched["api_key_env"] == ""
    # A custom endpoint from the old provider must not follow the switch.
    assert patched["base_url"] is None and patched["extra_body"] is None
    assert patched["temperature"] == 0.3  # unrelated settings survive
    assert current["provider"] == "openai"  # input is not mutated


def test_switching_to_a_key_provider_uses_its_default_variable_and_clears_old_endpoint():
    current = {"provider": "ollama", "model": "llama3.1", "api_key_env": "", "base_url": "http://localhost:11434/v1"}
    patched = choose_provider(current, "anthropic", "claude-sonnet-5-5", "")
    assert patched["api_key_env"] == "ANTHROPIC_API_KEY"
    assert patched["base_url"] is None


def test_same_provider_keeps_custom_endpoint_and_chosen_key_variable():
    current = {"provider": "openai", "model": "gpt-4", "api_key_env": "OPENAI_API_KEY", "base_url": "https://proxy.example/v1"}
    patched = choose_provider(current, "openai", "gpt-5", "WORK_OPENAI_KEY")
    assert patched["base_url"] == "https://proxy.example/v1"
    assert patched["api_key_env"] == "WORK_OPENAI_KEY" and patched["model"] == "gpt-5"


def test_choice_clears_a_fallback_chain_that_would_override_it():
    patched = choose_provider({"provider": "openai", "provider_chain": "openai,ollama"}, "claude-cli", "opus")
    assert patched["provider_chain"] is None


def test_azure_gets_its_endpoint_settings_and_others_lose_them():
    azure = choose_provider({"provider": "openai"}, "azure", "my-deployment", "")
    assert azure["azure_endpoint_env"] == "AZURE_OPENAI_ENDPOINT" and azure["api_version"]
    back = choose_provider(azure, "openai", "gpt-4", "")
    assert back["azure_endpoint_env"] is None and back["api_version"] is None


@pytest.mark.parametrize("provider", ["not-a-provider", None, 7, "openai-chatgpt"])
def test_unselectable_providers_are_rejected(provider):
    with pytest.raises(ValueError):
        choose_provider({}, provider, "m", "K")


@pytest.mark.parametrize("model", ["", "   ", None, 5, "has space", "x" * 201, "a;b"])
def test_bad_model_names_are_rejected(model):
    with pytest.raises(ValueError):
        choose_provider({}, "openai", model, "OPENAI_API_KEY")


@pytest.mark.parametrize("model", ["gpt-4", "claude-sonnet-5-5", "llama3.1:8b", "org/model@v1", "sonnet"])
def test_real_model_names_are_accepted(model):
    assert choose_provider({}, "openai", model, "OPENAI_API_KEY")["model"] == model


def test_a_pasted_api_key_is_refused_and_never_echoed():
    secret = "sk-proj-THIS-IS-A-REAL-LOOKING-SECRET-123"
    with pytest.raises(ValueError) as exc_info:
        choose_provider({}, "openai", "gpt-4", secret)
    assert secret not in str(exc_info.value) and "NAME of an environment variable" in str(exc_info.value)


# ---- options --------------------------------------------------------------------------------

def test_every_provider_is_offered_with_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    options = {o["id"]: o for o in provider_options()}
    assert set(options) == {p.value for p in AIProvider}
    assert options["openai"]["ready"] is True and options["anthropic"]["ready"] is False
    assert "ANTHROPIC_API_KEY" in options["anthropic"]["hint"]
    assert options["claude-cli"]["needs_key"] is False and options["claude-cli"]["models"] == ["sonnet", "opus", "haiku"]
    assert options["openai-chatgpt"]["selectable"] is False
    assert options["azure"]["extra_env"] == ["AZURE_OPENAI_ENDPOINT"]


def test_claude_cli_readiness_follows_the_binary(monkeypatch):
    monkeypatch.setenv("HORIZON_CLAUDE_CLI", "/definitely/not/here")
    monkeypatch.setenv("PATH", "")
    cli = {o["id"]: o for o in provider_options()}["claude-cli"]
    assert cli["ready"] is False and "claude auth login" in cli["hint"]


def test_current_provider_is_judged_by_its_configured_key_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("WORK_KEY", "x")
    option = {o["id"]: o for o in provider_options("openai", "WORK_KEY")}["openai"]
    assert option["ready"] is True


def test_env_status_reports_state_never_values(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "super-secret")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-xxx")
    status = env_status("CUSTOM_VAR")
    assert status["OPENAI_API_KEY"] == "set" and status["DEEPSEEK_API_KEY"] == "missing"
    assert status["ANTHROPIC_API_KEY"] == "placeholder" and status["CUSTOM_VAR"] == "missing"
    assert "super-secret" not in json.dumps(status)


@pytest.mark.parametrize("value", [
    "sk-ant-xxx", "xxx", "sk-xxxxxxxx", "your-api-key", "YOUR_KEY_HERE", "<paste key>", "changeme",
    "https://your-resource.openai.azure.com", "   ",
])
def test_example_placeholders_do_not_count_as_a_key(monkeypatch, value):
    monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    option = {o["id"]: o for o in provider_options()}["anthropic"]
    assert option["ready"] is False
    if value.strip():
        assert "placeholder" in option["hint"] and value not in option["hint"]


@pytest.mark.parametrize("value", ["sk-ant-api03-Zk3Qm9aL2vTt", "AIzaSyD-9tSrke72PouQMnMX", "a1b2c3d4e5f6"])
def test_real_looking_keys_count_as_set(monkeypatch, value):
    monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    assert {o["id"]: o for o in provider_options()}["anthropic"]["ready"] is True


def test_service_ai_options_describes_the_current_config(tmp_path):
    options = PickService(runs_root=tmp_path / "r").ai_options(example_config())
    assert options["current"] == {"provider": "openai", "model": "gpt-4", "api_key_env": "OPENAI_API_KEY"}
    assert options["chain"] is None and options["providers"] and "OPENAI_API_KEY" in options["env_set"]


# ---- apply_ai_choice ------------------------------------------------------------------------

def test_apply_returns_validated_config_text_without_touching_other_sections():
    before = json.loads(example_config_text())
    after = json.loads(PickService.apply_ai_choice(example_config_text(), "claude-cli", "haiku"))
    assert after["ai"]["provider"] == "claude-cli" and after["ai"]["model"] == "haiku"
    assert {k: v for k, v in after.items() if k != "ai"} == {k: v for k, v in before.items() if k != "ai"}
    Config.model_validate(_expand_env_vars(after))  # Horizon accepts it


@pytest.mark.parametrize("text, fragment", [("{nope", "Not valid JSON"), ("[1]", "must be a JSON object")])
def test_apply_rejects_unusable_text(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        PickService.apply_ai_choice(text, "claude-cli", "sonnet")


def test_apply_repairs_a_missing_or_broken_ai_section():
    text = json.dumps({k: v for k, v in json.loads(example_config_text()).items() if k != "ai"})
    assert json.loads(PickService.apply_ai_choice(text, "ollama", "llama3.1"))["ai"]["provider"] == "ollama"


# ---- HTTP routes ----------------------------------------------------------------------------

@pytest.fixture()
def ui(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    import src.pick_ui as pick_ui

    service = PickService(runs_root=tmp_path / "r")
    config = example_config()
    monkeypatch.setattr(service, "_build_context", lambda **kw: (SimpleNamespace(config=config), [], []))
    monkeypatch.setattr(pick_ui, "_service", service)
    return TestClient(pick_ui.app, base_url="http://127.0.0.1:8766"), service


def test_get_ai_lists_providers_and_current_choice(ui):
    client, _ = ui
    data = client.get("/api/ai").json()
    assert data["current"]["provider"] == "openai"
    assert "claude-cli" in {p["id"] for p in data["providers"]}


def test_apply_route_returns_patched_text_and_guards_the_request(ui):
    client, _ = ui
    body = {"text": example_config_text(), "provider": "claude-cli", "model": "sonnet"}
    assert client.post("/api/ai/apply", json=body).status_code == 403  # no UI header
    response = client.post("/api/ai/apply", json=body, headers=HEADERS)
    assert response.status_code == 200
    assert json.loads(response.json()["text"])["ai"]["provider"] == "claude-cli"


@pytest.mark.parametrize("body", [
    {"text": "{}", "provider": "bogus", "model": "m"},
    {"text": "{}", "provider": "openai", "model": "m", "api_key_env": "sk-not-a-name"},
    {"provider": "openai", "model": "m"},
    {"text": 5, "provider": "openai", "model": "m"},
])
def test_apply_route_rejects_bad_requests_with_a_message(ui, body):
    client, _ = ui
    response = client.post("/api/ai/apply", json=body, headers=HEADERS)
    assert response.status_code == 400 and response.json()["error"]


def test_apply_route_rejects_foreign_hosts(ui):
    from starlette.testclient import TestClient

    import src.pick_ui as pick_ui

    evil = TestClient(pick_ui.app, base_url="http://evil.example")
    assert evil.get("/api/ai").status_code == 403
    assert evil.post("/api/ai/apply", json={}, headers=HEADERS).status_code == 403


def test_check_route_reports_success(ui, monkeypatch):
    client, _ = ui

    class Fake:
        async def complete(self, system, user, temperature=None, max_tokens=None):
            return '{"ok": true}'

    monkeypatch.setattr("src.pick.create_ai_client", lambda ai: Fake())
    data = client.post("/api/ai/check", json={}, headers=HEADERS).json()
    assert data["ok"] is True and data["provider"] == "openai" and data["model"] == "gpt-4"


def test_check_route_surfaces_provider_problems(ui, monkeypatch):
    client, _ = ui

    def broken(ai):
        raise AIProviderUnavailableError("Claude CLI is not logged in. Run `claude auth login`.")

    monkeypatch.setattr("src.pick.create_ai_client", broken)
    response = client.post("/api/ai/check", json={}, headers=HEADERS)
    assert response.status_code == 500 and "claude auth login" in response.json()["error"]
