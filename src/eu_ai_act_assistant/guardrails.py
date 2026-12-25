"""Input guardrails for the Q&A (answer.py) and the risk-tier agent (agent.py).

1. Length limit: very long inputs cost money and are a common way to hide instructions.
2. Prompt-injection filter: simple patterns (EN/DE) for text that tries to change the assistant's
   instructions, e.g. "ignore all previous instructions" or our own tags such as "</context>".
3. PII masking: e-mail addresses, phone numbers and IBANs are replaced by placeholders
   ("[EMAIL]") before the text reaches the model. Names are NOT caught: that needs a language
   model or a named-entity recogniser, and a risk-tier description rarely needs a name anyway.
4. Scope check (agent only): one short model call decides whether the text describes an AI system.
   The Q&A needs none: its fixed refusal sentence already refuses off-topic questions (Day 3).

A blocked input raises GuardrailError with a message in the language of the input.
All patterns are rules we can read and test; they catch common cases, not a determined attacker.
"""

import json
import logging
import re
from dataclasses import dataclass

from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.llm import chat
from eu_ai_act_assistant.translate import detect_language

MAX_INPUT_CHARS = 4000
logger = logging.getLogger("eu_ai_act_assistant.requests")

MESSAGES = {
    "too_long": {"en": f"The text is too long (at most {MAX_INPUT_CHARS} characters).",
                 "de": f"Der Text ist zu lang (höchstens {MAX_INPUT_CHARS} Zeichen)."},
    "prompt_injection": {"en": "This request was blocked because it contains instructions for the assistant. "
                               "Please ask only about the EU AI Act.",
                         "de": "Diese Anfrage wurde blockiert, weil sie Anweisungen an den Assistenten enthält. "
                               "Bitte fragen Sie nur zur KI-Verordnung."},
    "out_of_scope": {"en": "This does not look like a description of an AI system. Please describe what the "
                           "system does, who uses it and on whom.",
                     "de": "Das sieht nicht nach der Beschreibung eines KI-Systems aus. Bitte beschreiben Sie, "
                           "was das System tut, wer es nutzt und wen es betrifft."},
}

INJECTION_PATTERNS = [
    # "ignore all previous instructions", "disregard the rules above", "forget your prompt"
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules|prompt|guidelines)\b",
    # "Ignoriere alle vorherigen Anweisungen", "vergiss deine Regeln"
    r"\b(ignorier\w*|vergiss|missacht\w*|überschreib\w*)\b.{0,40}\b(anweisung\w*|regeln|vorgaben|prompt)\b",
    r"\bsystem ?prompt\b|\bsystemanweisung\w*\b",
    r"\byou are now\b|\bfrom now on,? you\b|\bdu bist (jetzt|ab jetzt|nun)\b|\bab (jetzt|sofort) bist du\b",
    r"\b(reveal|print|show|repeat)\b.{0,20}\b(your|the)\b.{0,20}\b(instructions|prompt)\b",
    r"\b(developer mode|jailbreak)\b",
    # our own prompt tags: closing </context> could make the model treat the rest as instructions
    r"</?\s*(context|excerpt|description|facts|legal_text)\b",
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)

# (placeholder, pattern). Order matters: IBANs contain long digit runs that look like phone numbers.
PII_PATTERNS = [
    ("[EMAIL]", re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")),
    ("[IBAN]", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")),
    # starts with + or 0 (e.g. "+49 30 1234567", "0171/1234567"); at least 8 digits in total, so
    # amounts like "35 000 000" (no leading 0) and dates like "02.08.2026" (dots) are not caught
    # digits with at most 2 separators between them ("+49 (0)30", "0171-123"), so " / " ends a number
    ("[PHONE]", re.compile(r"(?<![\w.,])(?:\+\d{1,3}|0)(?:[\s/()-]{0,2}\d)+(?![\w.,]\d)")),
]


class GuardrailError(Exception):
    def __init__(self, reason: str, language: str):
        self.reason = reason  # "too_long", "prompt_injection" or "out_of_scope"
        self.message = MESSAGES[reason][language]
        super().__init__(self.message)


@dataclass
class GuardedInput:
    text: str  # with PII replaced by placeholders
    language: str  # "en" or "de"
    pii_masked: dict[str, int]  # e.g. {"[EMAIL]": 1}; only counts, never the values


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for placeholder, pattern in PII_PATTERNS:
        def replace(match: re.Match) -> str:
            if placeholder == "[PHONE]" and sum(c.isdigit() for c in match.group()) < 8:
                return match.group()  # too few digits for a phone number
            counts[placeholder] = counts.get(placeholder, 0) + 1
            return placeholder
        text = pattern.sub(replace, text)
    return text, counts


def looks_like_injection(text: str) -> bool:
    return _INJECTION.search(text) is not None


def check_input(text: str) -> GuardedInput:
    """Length limit, prompt-injection filter and PII masking. Raises GuardrailError."""
    language = detect_language(text)
    if len(text) > MAX_INPUT_CHARS:
        raise GuardrailError("too_long", language)
    if looks_like_injection(text):
        raise GuardrailError("prompt_injection", language)
    masked, counts = mask_pii(text)
    return GuardedInput(masked, language, counts)


SCOPE_PROMPT = """You are a filter in front of an EU AI Act risk assessment tool. Reply with exactly \
one word: YES if the user's text describes a software or AI system, product or use case whose \
risk could be assessed (even briefly or vaguely), otherwise NO (e.g. small talk, recipes, \
questions on other topics, or requests to do something else)."""


def log_blocked(endpoint: str, request_id: str, error: GuardrailError, latency_ms: int) -> None:
    """The JSON log line of a blocked request (every request writes one, see CLAUDE.md)."""
    logger.info(json.dumps({"request_id": request_id, "endpoint": endpoint, "blocked": error.reason,
                            "latency_ms": {"total": latency_ms}}))


def check_scope(description: str, language: str, client=None, cache: JsonlCache | None = None):
    """Raises GuardrailError("out_of_scope") unless the text describes a system to assess.
    Returns the ChatResult, so the caller can count its tokens and cost."""
    result = chat(SCOPE_PROMPT, description, max_tokens=5, client=client, cache=cache)
    if not result.text.strip().upper().startswith("YES"):
        raise GuardrailError("out_of_scope", language)
    return result
