"""Tests for language detection and question translation (fake Bedrock client)."""

from eu_ai_act_assistant.translate import detect_language, translate_question
from tests.test_answer import fake_bedrock


def test_detect_language():
    assert detect_language("Ab wann gelten die Pflichten für Hochrisiko-KI-Systeme?") == "de"
    assert detect_language("When do the high-risk obligations apply?") == "en"
    assert detect_language("Artikel 113") == "en"  # no stopwords: tie counts as English


def test_german_question_is_translated_to_english():
    bedrock = fake_bedrock([{"text": "When do the obligations apply?"}])
    result = translate_question("Ab wann gelten die Pflichten?", client=bedrock)
    assert result.translations == {"en": "When do the obligations apply?"}
    assert "into English" in bedrock.converse.call_args.kwargs["system"][0]["text"]


def test_english_question_is_translated_to_german():
    bedrock = fake_bedrock([{"text": "Ab wann gelten die Pflichten?"}])
    result = translate_question("When do the obligations apply?", client=bedrock)
    assert set(result.translations) == {"de"}
    assert (result.input_tokens, result.output_tokens) == (1000, 100)


def test_translation_uses_its_own_model():
    bedrock = fake_bedrock([{"text": "When do the obligations apply?"}])
    translate_question("Ab wann gelten die Pflichten?", client=bedrock)
    assert bedrock.converse.call_args.kwargs["modelId"] == "test.translate-model"  # not CHAT_MODEL_ID
