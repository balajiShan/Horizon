"""Configs written before email/webhook/WeChat delivery was removed must still load."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.models import Config

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "config.example.json"


def example() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_config_has_no_delivery_sections():
    assert not {"email", "webhook", "wechat"} & set(example())
    Config.model_validate(example())


@pytest.mark.parametrize("section", [
    {"enabled": False, "smtp_server": "smtp.example.com", "email_address": "a@example.com"},
    {"enabled": False, "url_env": "HORIZON_WEBHOOK_URL"},
    {"enabled": False, "chunk_size": 4000},
    None,
])
@pytest.mark.parametrize("name", ["email", "webhook", "wechat"])
def test_disabled_or_empty_legacy_sections_are_ignored(name, section):
    config = Config.model_validate({**example(), name: section})
    assert not hasattr(config, name)


@pytest.mark.parametrize("name", ["email", "webhook", "wechat"])
def test_an_enabled_legacy_section_fails_loudly_instead_of_silently_stopping(name):
    with pytest.raises(ValidationError, match=f"{name} delivery is no longer supported"):
        Config.model_validate({**example(), name: {"enabled": True}})


def test_unrelated_unknown_keys_are_still_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({**example(), "not_a_section": {}})
