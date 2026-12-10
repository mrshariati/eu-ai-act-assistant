"""Tests for the answer pipeline with fake Bedrock and Qdrant clients (no network calls)."""

import io
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

from eu_ai_act_assistant.answer import FALLBACK_NOTE, answer_question, build_prompt, citation_label
from eu_ai_act_assistant.config import estimate_cost
from eu_ai_act_assistant.llm import chat
from eu_ai_act_assistant.retrieval import Hit, point_id

ART_5 = {"chunk_id": "en-art-5", "doc_type": "article", "number": "5", "part": None, "language": "en",
         "text": "Article 5 – Prohibited AI practices\n1. The following AI practices shall be prohibited: ...",
         "source_url": "https://example.test#art_5"}
ANNEX_III_4 = {"chunk_id": "de-annex-iii-4", "doc_type": "annex", "number": "III", "part": "4", "language": "de",
               "text": "ANHANG III – ...\n4. Beschäftigung ...", "source_url": "https://example.test#anx_III"}


def fake_bedrock(answer_content: list[dict]) -> MagicMock:
    """A fake Bedrock client: invoke_model returns a Titan embedding, converse returns answer_content."""
    client = MagicMock()
    client.invoke_model.return_value = {
        "body": io.BytesIO(json.dumps({"embedding": [0.1] * 1024, "inputTextTokenCount": 7}).encode())
    }
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": answer_content}},
        "usage": {"inputTokens": 1000, "outputTokens": 100, "totalTokens": 1100},
    }
    return client


def fake_qdrant(payloads: list[dict]) -> MagicMock:
    client = MagicMock()
    points = [SimpleNamespace(payload=p, score=0.5) for p in payloads]
    client.query_points.return_value = SimpleNamespace(points=points)
    return client


def test_chat_takes_first_text_block_after_reasoning():
    content = [{"reasoningContent": {"reasoningText": {"text": "thinking..."}}}, {"text": " The answer. "}]
    result = chat("system", "question", client=fake_bedrock(content))
    assert result.text == "The answer."
    assert (result.input_tokens, result.output_tokens) == (1000, 100)


def test_citation_labels():
    assert citation_label(ART_5) == "Article 5"
    assert citation_label(ANNEX_III_4) == "Annex III, point 4"
    assert citation_label({"doc_type": "article", "number": "3", "part": "4"}) == "Article 3, point (4)"
    assert citation_label({"doc_type": "annex", "number": "I", "part": "A"}) == "Annex I, section A"
    assert citation_label({"doc_type": "annex", "number": "II", "part": None}) == "Annex II"


def test_prompt_contains_labelled_excerpts_and_question():
    prompt = build_prompt("What is prohibited?", [Hit("en-art-5", 0.5, ART_5)])
    assert '<excerpt label="Article 5" language="en">' in prompt
    assert "Article 5 – Prohibited AI practices" in prompt
    assert prompt.endswith("Question: What is prohibited?")


def test_answer_question_end_to_end_with_fakes(caplog):
    bedrock = fake_bedrock([{"text": "Subliminal techniques are prohibited (Article 5(1)(a)).\n\nNote: This is not legal advice."}])
    qdrant = fake_qdrant([ART_5])
    with caplog.at_level(logging.INFO, logger="eu_ai_act_assistant.requests"):
        answer = answer_question("What is prohibited?", k=3, language="en", qdrant=qdrant, bedrock=bedrock)

    assert answer.text.endswith("Note: This is not legal advice.")
    assert FALLBACK_NOTE not in answer.text
    assert [h.chunk_id for h in answer.sources] == ["en-art-5"]

    # The (hybrid) search used k and the language filter in every prefetch.
    kwargs = qdrant.query_points.call_args.kwargs
    assert kwargs["collection_name"] == "test_collection"
    assert kwargs["limit"] == 3 + 10  # k + TIE_MARGIN
    assert all(p.filter.must[0].match.value == "en" for p in kwargs["prefetch"])

    # Exactly one JSON log line, without the question text.
    log = json.loads(caplog.records[-1].getMessage())
    assert log["request_id"] == answer.request_id
    assert (log["input_tokens"], log["output_tokens"], log["embed_tokens"]) == (1000, 100, 7)
    assert log["chunks_used"] == 1
    assert set(log["latency_ms"]) == {"translate", "retrieval", "rerank", "llm", "total"}
    assert log["latency_ms"]["rerank"] is None and log["rerank"] is None  # off by default
    assert log["retrieval_mode"] == "hybrid"
    assert log["cost_usd"] > 0
    assert "prohibited" not in caplog.records[-1].getMessage()


def test_disclaimer_is_added_when_model_forgets_it():
    bedrock = fake_bedrock([{"text": "Ja, Anhang III Nummer 4."}])
    answer = answer_question("Bewerber?", qdrant=fake_qdrant([ANNEX_III_4]), bedrock=bedrock)
    assert answer.text == f"Ja, Anhang III Nummer 4.\n\n{FALLBACK_NOTE}"


def test_point_id_is_stable_uuid():
    assert point_id("en-art-5") == point_id("en-art-5")
    assert point_id("en-art-5") != point_id("de-art-5")


def test_estimate_cost():
    assert estimate_cost("amazon.titan-embed-text-v2:0", 1_000_000) == 0.02
    assert estimate_cost("unknown-model", 100, 100) is None


def converse_reply(text: str, input_tokens: int = 1000, output_tokens: int = 100) -> dict:
    return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens}}


def test_rerank_reorders_sources_and_is_logged_separately(caplog):
    bedrock = fake_bedrock([])
    # Both fake hits have score 0.5, so search sorts the tie by chunk ID: [de-annex-iii-4, en-art-5].
    # First converse call = reranker ("2, 1": en-art-5 first), second = the answer.
    bedrock.converse.side_effect = [converse_reply("2, 1", 3000, 5),
                                    converse_reply("Subliminal techniques (Article 5).\n\nNote: This is not legal advice.")]
    qdrant = fake_qdrant([ANNEX_III_4, ART_5])
    with caplog.at_level(logging.INFO, logger="eu_ai_act_assistant.requests"):
        answer = answer_question("Bewerber?", k=1, use_rerank=True, use_translate=False, qdrant=qdrant, bedrock=bedrock)

    assert [h.chunk_id for h in answer.sources] == ["en-art-5"]
    assert qdrant.query_points.call_args.kwargs["limit"] == 20 + 10  # reranker candidates + TIE_MARGIN
    log = json.loads(caplog.records[-1].getMessage())
    assert log["rerank"]["input_tokens"] == 3000 and log["rerank"]["output_tokens"] == 5
    assert log["rerank"]["cost_usd"] == round(estimate_cost("qwen.qwen3-235b-a22b-2507-v1:0", 3000, 5), 6)
    assert log["latency_ms"]["rerank"] is not None
    assert log["input_tokens"] == 1000  # the answer call only
    assert log["cost_usd"] > log["rerank"]["cost_usd"]  # total includes the rerank cost
    assert log["chunks_used"] == 1


def test_translate_feeds_bm25_and_is_logged(caplog):
    bedrock = fake_bedrock([])
    bedrock.converse.side_effect = [converse_reply("When do the obligations apply?", 50, 10),
                                    converse_reply("Ab 2027.\n\nHinweis: Dies ist keine Rechtsberatung.")]
    qdrant = fake_qdrant([ANNEX_III_4])
    with caplog.at_level(logging.INFO, logger="eu_ai_act_assistant.requests"):
        answer_question("Ab wann gelten die Pflichten?", qdrant=qdrant, bedrock=bedrock)  # on by default

    # dense + BM25 (de, original) + BM25 (en, translation)
    assert len(qdrant.query_points.call_args.kwargs["prefetch"]) == 3
    log = json.loads(caplog.records[-1].getMessage())
    assert log["translate"]["input_tokens"] == 50
    assert log["latency_ms"]["translate"] is not None


def test_is_refusal_recognises_both_sentences_tolerantly():
    from eu_ai_act_assistant.answer import REFUSAL, is_refusal
    assert is_refusal(REFUSAL["en"] + "\n\nNote: This is not legal advice.")
    assert is_refusal("  der ABGERUFENE Text der KI-Verordnung\ndeckt diese Frage nicht ab")
    assert not is_refusal("Subliminal techniques are prohibited (Article 5(1)(a)).")
    # A real answer that ends with the sentence is an answer, not a refusal.
    assert not is_refusal("Subliminal techniques are prohibited (Article 5(1)(a)).\n\n" + REFUSAL["en"])


def test_prompt_contains_the_refusal_sentences():
    from eu_ai_act_assistant.answer import REFUSAL, SYSTEM_PROMPT
    assert REFUSAL["en"] in SYSTEM_PROMPT and REFUSAL["de"] in SYSTEM_PROMPT


def test_refusal_is_returned_and_logged(caplog):
    from eu_ai_act_assistant.answer import REFUSAL
    bedrock = fake_bedrock([{"text": REFUSAL["en"] + "\n\nNote: This is not legal advice."}])
    with caplog.at_level(logging.INFO, logger="eu_ai_act_assistant.requests"):
        answer = answer_question("What is the capital of France?", qdrant=fake_qdrant([ART_5]), bedrock=bedrock)
    assert answer.refused
    assert json.loads(caplog.records[-1].getMessage())["refused"] is True


def test_normal_answer_is_not_a_refusal():
    bedrock = fake_bedrock([{"text": "Subliminal techniques (Article 5(1)(a)).\n\nNote: This is not legal advice."}])
    assert not answer_question("What is prohibited?", qdrant=fake_qdrant([ART_5]), bedrock=bedrock).refused


def test_no_translation_call_when_it_would_not_be_used():
    for question, options in (("What is prohibited?", {"language": "en"}),  # only English chunks are searched
                              ("What is prohibited?", {"mode": "dense"}),
                              ("What is prohibited?", {"use_translate": False})):
        bedrock = fake_bedrock([{"text": "Answer (Article 5).\n\nNote: This is not legal advice."}])
        answer = answer_question(question, qdrant=fake_qdrant([ART_5]), bedrock=bedrock, **options)
        assert bedrock.converse.call_count == 1 and answer.log["translate"] is None, options


def test_cross_language_search_is_translated():
    bedrock = fake_bedrock([{"text": "x"}])
    answer = answer_question("Welche Praktiken sind verboten?", language="en", qdrant=fake_qdrant([ART_5]), bedrock=bedrock)
    assert bedrock.converse.call_count == 2 and answer.log["translate"] is not None


def test_refusal_with_non_breaking_hyphen_is_recognised():
    from eu_ai_act_assistant.answer import REFUSAL, is_refusal

    assert is_refusal(REFUSAL["de"].replace("-", "\u2011"))  # gpt-oss writes "KI\u2011Verordnung"
