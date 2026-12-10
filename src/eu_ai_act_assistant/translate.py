"""Cross-language search: detect the question's language and translate it for the BM25 search.

Dense (Titan) vectors already match a German question to English text. BM25 only matches
the same words, so a German question finds nothing in the English chunks. So a chat model
(TRANSLATE_MODEL_ID) translates the question, and each language's BM25 search gets text in its
own language (see retrieval.search, `translations`).
"""

import re
from dataclasses import dataclass

from eu_ai_act_assistant.config import get_settings
from eu_ai_act_assistant.embeddings import BM25_LANGUAGES, bm25_model
from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.llm import chat

LANGUAGE_NAMES = {"en": "English", "de": "German"}

SYSTEM_PROMPT = """Translate the user's question about the EU AI Act into {target}.
Use the legal terms of the official {target} version of the AI Act \
(e.g. "high-risk AI system" / "Hochrisiko-KI-System", "provider" / "Anbieter", "deployer" / "Betreiber").
Reply only with the translation."""


def detect_language(text: str) -> str:
    """"en" or "de": the language whose stopwords ("the", "of" / "der", "die") occur most
    often in the text. Uses fastembed's BM25 stopword lists, so no extra model or call.
    Ties (e.g. no stopwords at all) count as English."""
    words = re.findall(r"\w+", text.lower())
    counts = {lang: sum(w in bm25_model(lang).model.stopwords for w in words) for lang in BM25_LANGUAGES}
    return "de" if counts["de"] > counts["en"] else "en"


@dataclass
class TranslationResult:
    translations: dict[str, str]  # e.g. {"en": "When do ...?"} for a German question
    input_tokens: int
    output_tokens: int
    model_id: str
    latency_ms: int


def translate_question(question: str, client=None, cache: JsonlCache | None = None) -> TranslationResult:
    """Translate the question into every other language we index."""
    source = detect_language(question)
    translations: dict[str, str] = {}
    input_tokens = output_tokens = latency_ms = 0
    model_id = ""
    for target in BM25_LANGUAGES:
        if target == source:
            continue
        result = chat(SYSTEM_PROMPT.format(target=LANGUAGE_NAMES[target]), question,
                      model_id=get_settings().translate_model_id, max_tokens=200, client=client, cache=cache)
        translations[target] = result.text
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        latency_ms += result.latency_ms
        model_id = result.model_id
    return TranslationResult(translations, input_tokens, output_tokens, model_id, latency_ms)
