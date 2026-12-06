"""Tests for the chat-model reranker with a fake Bedrock client."""

from eu_ai_act_assistant.rerank import EXCERPT_CHARS, build_prompt, parse_ranking, rerank
from eu_ai_act_assistant.retrieval import Hit
from tests.test_answer import fake_bedrock


def hits(n: int) -> list[Hit]:
    return [Hit(f"en-art-{i}", 0.0, {"text": f"Article {i}\n" + "x" * 2000}) for i in range(1, n + 1)]


def test_parse_ranking_keeps_valid_numbers_once_in_order():
    assert parse_ranking("3, 1, 3, 9, 0, 2", n=4) == [2, 0, 1]


def test_parse_ranking_handles_extra_text():
    assert parse_ranking("Ranking: [2] then [1]", n=2) == [1, 0]


def test_rerank_puts_named_hits_first():
    result = rerank("q", hits(4), k=2, client=fake_bedrock([{"text": "4, 2"}]))
    assert [h.chunk_id for h in result.hits] == ["en-art-4", "en-art-2"]
    assert (result.input_tokens, result.output_tokens) == (1000, 100)


def test_unusable_reply_keeps_search_order():
    result = rerank("q", hits(3), k=3, client=fake_bedrock([{"text": "I cannot rank these."}]))
    assert [h.chunk_id for h in result.hits] == ["en-art-1", "en-art-2", "en-art-3"]


def test_short_reply_is_filled_up_in_search_order():
    result = rerank("q", hits(4), k=3, client=fake_bedrock([{"text": "3"}]))
    assert [h.chunk_id for h in result.hits] == ["en-art-3", "en-art-1", "en-art-2"]


def test_prompt_numbers_and_shortens_excerpts():
    prompt = build_prompt("When?", hits(2))
    assert prompt.startswith("Question: When?") and "[1] Article 1" in prompt and "[2] Article 2" in prompt
    assert len(prompt) < 2 * (EXCERPT_CHARS + 10) + 50
