"""What the settings UI offers for choosing an AI provider, and how a choice edits the config.

Kept free of web code so the rules (which fields a provider switch must reset, what
counts as a valid environment-variable name) can be tested directly.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from ..models import AI_PROVIDER_DEFAULTS, AIProvider

PROVIDER_LABELS = {
    AIProvider.CLAUDE_CLI: "Claude CLI (your Claude subscription)",
    AIProvider.ANTHROPIC: "Anthropic API",
    AIProvider.OPENAI: "OpenAI API",
    AIProvider.GEMINI: "Google Gemini API",
    AIProvider.AZURE: "Azure OpenAI",
    AIProvider.DEEPSEEK: "DeepSeek API",
    AIProvider.MINIMAX: "MiniMax API",
    AIProvider.ALI: "Alibaba DashScope (Qwen)",
    AIProvider.DOUBAO: "Doubao",
    AIProvider.OLLAMA: "Ollama (models on this computer)",
    AIProvider.OPENAI_CHATGPT: "ChatGPT plan (set up in a terminal)",
}

# Providers that sign in some other way than an API key read from the environment.
KEYLESS = {AIProvider.CLAUDE_CLI, AIProvider.OLLAMA, AIProvider.OPENAI_CHATGPT}
# Needs an account-specific model and an OAuth login that only the terminal flow can do.
NOT_SELECTABLE = {AIProvider.OPENAI_CHATGPT}
MODEL_SUGGESTIONS = {AIProvider.CLAUDE_CLI: ["sonnet", "opus", "haiku"]}

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,99}$")
_MODEL_NAME = re.compile(r"^[A-Za-z0-9._:/@+-]{1,200}$")


# Values copied from .env.example (sk-ant-xxx, https://your-resource...) are not real credentials.
_PLACEHOLDER = re.compile(r"x{3,}|(?:^|[/:@.])your[-_ ]|<[^>]*>|change[-_ ]?me", re.IGNORECASE)


def _env_state(name: str) -> str:
    """'set', 'placeholder' or 'missing'. The value itself is never returned."""
    value = os.getenv(name, "").strip() if name else ""
    if not value:
        return "missing"
    return "placeholder" if _PLACEHOLDER.search(value) else "set"


def _is_set(name: str) -> bool:
    return _env_state(name) == "set"


def _problem(name: str) -> str:
    if _env_state(name) == "placeholder":
        return f"{name} still holds the placeholder from .env.example"
    return f"{name} is not set"


def _describe(provider: AIProvider, key_env: str) -> tuple[Optional[bool], str]:
    """Return (ready, hint) for one provider. ``ready`` is None when it can't be checked here."""
    if provider == AIProvider.CLAUDE_CLI:
        from .claude_cli import resolve_executable

        path = resolve_executable()
        if path:
            return True, (
                f"Uses your Claude subscription through the claude CLI ({path}); no API key. "
                "Press Test to confirm you are signed in."
            )
        return False, (
            "The claude CLI was not found. Install Claude Code, then run `claude auth login` in a terminal."
        )
    if provider == AIProvider.OLLAMA:
        return True, "Runs models on this computer. No key needed; Ollama must be running."
    if provider == AIProvider.OPENAI_CHATGPT:
        return None, "Sign in with `horizon-chatgpt login` in a terminal, then edit the JSON below."
    if provider == AIProvider.AZURE:
        endpoint = AI_PROVIDER_DEFAULTS[provider]["azure_endpoint_env"]
        problems = [_problem(name) for name in (key_env, endpoint) if not _is_set(name)]
        if problems:
            return False, f"{'; '.join(problems)}. Put the real values in .env."
        return True, f"{key_env} and {endpoint} are set."
    if _is_set(key_env):
        return True, f"{key_env} is set in your environment."
    return False, f"{_problem(key_env)}. Put your real key in .env (no restart needed)."


def provider_options(current_provider: str = "", current_key_env: str = "") -> List[Dict[str, Any]]:
    """Every provider the UI can show, with defaults and whether it looks ready to use."""
    options = []
    for provider, label in PROVIDER_LABELS.items():
        defaults = AI_PROVIDER_DEFAULTS[provider]
        key_env = defaults.get("api_key_env", "")
        # For the provider already in use, judge readiness by the variable the config names.
        if provider.value == current_provider and current_key_env and provider not in KEYLESS:
            key_env = current_key_env
        ready, hint = _describe(provider, key_env)
        options.append({
            "id": provider.value,
            "label": label,
            "default_model": defaults.get("model", ""),
            "models": MODEL_SUGGESTIONS.get(provider, [defaults["model"]] if defaults.get("model") else []),
            "api_key_env": defaults.get("api_key_env", ""),
            "needs_key": provider not in KEYLESS,
            "extra_env": [defaults["azure_endpoint_env"]] if provider == AIProvider.AZURE else [],
            "selectable": provider not in NOT_SELECTABLE,
            "ready": ready,
            "hint": hint,
        })
    return options


def env_status(extra: Optional[str] = None) -> Dict[str, str]:
    """State of each key variable the UI may show: 'set', 'placeholder' or 'missing'. Never values."""
    names = {d["api_key_env"] for d in AI_PROVIDER_DEFAULTS.values() if d.get("api_key_env")}
    names.add(AI_PROVIDER_DEFAULTS[AIProvider.AZURE]["azure_endpoint_env"])
    if extra:
        names.add(extra)
    return {name: _env_state(name) for name in sorted(names)}


def choose_provider(
    ai: Dict[str, Any], provider: Any, model: Any, api_key_env: Any = None
) -> Dict[str, Any]:
    """Return a copy of the ``ai`` config section switched to ``provider``/``model``.

    Raises ValueError with a message that is safe to show: it never repeats the
    rejected API-key text, which may be a real secret pasted into the wrong field.
    """
    try:
        chosen = AIProvider(provider)
    except ValueError:
        raise ValueError("Unknown AI provider.") from None
    if chosen in NOT_SELECTABLE:
        raise ValueError(
            "The ChatGPT plan is set up with `horizon-chatgpt login` in a terminal; "
            "it cannot be chosen from here."
        )

    model = model.strip() if isinstance(model, str) else ""
    if not model:
        raise ValueError("Enter a model name.")
    if not _MODEL_NAME.fullmatch(model):
        raise ValueError("The model name has characters a model name never contains.")

    defaults = AI_PROVIDER_DEFAULTS[chosen]
    patched = dict(ai)
    switching = patched.get("provider") != chosen.value

    if chosen in KEYLESS:
        patched["api_key_env"] = ""
    else:
        key_env = api_key_env.strip() if isinstance(api_key_env, str) else ""
        if not key_env:
            key_env = defaults["api_key_env"]
        if not _ENV_NAME.fullmatch(key_env):
            raise ValueError(
                "The API key field must hold the NAME of an environment variable, such as "
                f"{defaults['api_key_env']}, not the key itself. Put the key in your .env file."
            )
        patched["api_key_env"] = key_env

    patched["provider"] = chosen.value
    patched["model"] = model
    patched["chatgpt_account"] = None
    if patched.get("provider_chain"):
        # A fallback chain decides which providers really run, so a stale one would
        # silently override this choice.
        patched["provider_chain"] = None
    if switching:
        # A custom endpoint or request body belongs to the old provider; keeping it
        # could send the new provider's key to the wrong server.
        patched["base_url"] = None
        patched["extra_body"] = None
    if chosen == AIProvider.AZURE:
        patched["azure_endpoint_env"] = patched.get("azure_endpoint_env") or defaults["azure_endpoint_env"]
        patched["api_version"] = patched.get("api_version") or defaults["api_version"]
    else:
        patched["azure_endpoint_env"] = None
        patched["api_version"] = None
    return patched
