"""Tests for the question-embedding cache (fake Bedrock client, temporary cache file)."""

import json

import pytest

from eu_ai_act_assistant.answer import answer_question
from eu_ai_act_assistant.embedding_cache import CacheMissError, EmbeddingCache
from eu_ai_act_assistant.embeddings import cache_key, embed
from tests.test_answer import ART_5, fake_bedrock, fake_qdrant


def test_miss_calls_bedrock_and_writes_the_file(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb.jsonl")
    bedrock = fake_bedrock([])
    result = embed("What is prohibited?", kind="query", client=bedrock, cache=cache)
    assert bedrock.invoke_model.call_count == 1 and (cache.hits, cache.misses) == (0, 1)
    record = json.loads((tmp_path / "emb.jsonl").read_text())
    assert record["text"] == "What is prohibited?" and record["vector"] == result.vector and record["tokens"] == 7


def test_hit_reads_the_file_without_bedrock(tmp_path):
    path = tmp_path / "emb.jsonl"
    embed("What is prohibited?", kind="query", client=fake_bedrock([]), cache=EmbeddingCache(path))
    cache = EmbeddingCache(path)  # a new run loads the file
    bedrock = fake_bedrock([])
    result = embed("What is prohibited?", kind="query", client=bedrock, cache=cache)
    assert bedrock.invoke_model.call_count == 0 and cache.hits == 1
    assert result.tokens == 7  # original token count, so cost reports stay realistic


def test_key_depends_on_model_kind_and_text():
    base = cache_key("amazon.titan-embed-text-v2:0", "query", "x")
    assert base != cache_key("other-model", "query", "x")
    assert base != cache_key("amazon.titan-embed-text-v2:0", "passage", "x")
    assert base != cache_key("amazon.titan-embed-text-v2:0", "query", "y")


def test_read_only_cache_fails_instead_of_calling_bedrock(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb.jsonl", allow_new=False)
    bedrock = fake_bedrock([])
    with pytest.raises(CacheMissError, match="Run the evaluation locally"):
        embed("New question?", kind="query", client=bedrock, cache=cache)
    assert bedrock.invoke_model.call_count == 0


def test_answer_question_uses_the_cache(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb.jsonl")
    for _ in range(2):
        bedrock = fake_bedrock([{"text": "Answer (Article 5).\n\nNote: This is not legal advice."}])
        answer_question("What is prohibited?", qdrant=fake_qdrant([ART_5]), bedrock=bedrock, embed_cache=cache)
    assert (cache.misses, cache.hits) == (1, 1)
    assert bedrock.invoke_model.call_count == 0  # second run: no embedding call
