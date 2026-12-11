"""Shared test setup: fake settings, so unit tests never need .env or real AWS/Qdrant."""

import pytest

from eu_ai_act_assistant import config


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch):
    # load_dotenv() does not override variables that are already set, so these win over .env.
    monkeypatch.setenv("AWS_REGION", "eu-north-1")
    monkeypatch.setenv("EMBED_PROVIDER", "bedrock")
    monkeypatch.setenv("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
    monkeypatch.setenv("CHAT_MODEL_ID", "qwen.qwen3-235b-a22b-2507-v1:0")
    monkeypatch.setenv("TRANSLATE_MODEL_ID", "test.translate-model")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.test")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_collection")
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()
