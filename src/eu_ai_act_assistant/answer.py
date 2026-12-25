"""Answer a question about the AI Act: retrieve chunks, ask the chat model, log the request.

CLI:  uv run python -m eu_ai_act_assistant.answer "Was ist nach Artikel 5 verboten?"
      options: --no-translate (keyword search only with the original question),
               --rerank (chat model reorders 20 candidates)

Steps: [translate] -> search -> [rerank] -> answer. Translation is on by default and
reranking is off, because of the evaluation (Day 3); the log line has latency and cost per step.
"""

import argparse
import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Literal

from eu_ai_act_assistant.config import estimate_cost, get_settings
from eu_ai_act_assistant.guardrails import GuardrailError, check_input, log_blocked
from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.llm import chat
from eu_ai_act_assistant.rerank import RERANK_CANDIDATES, rerank
from eu_ai_act_assistant.retrieval import Hit, search
from eu_ai_act_assistant.translate import detect_language, translate_question

logger = logging.getLogger("eu_ai_act_assistant.requests")

# The fixed sentence for "the excerpts don't answer this". A fixed sentence lets code
# (is_refusal) and the evaluation (refusal rate) recognise a refusal reliably.
REFUSAL = {
    "en": "The retrieved text of the AI Act does not cover this question.",
    "de": "Der abgerufene Text der KI-Verordnung deckt diese Frage nicht ab.",
}

SYSTEM_PROMPT = f"""You answer questions about the EU AI Act: Regulation (EU) 2024/1689 \
as amended by Regulation (EU) 2026/1744, consolidated version of 27 July 2026.

Rules:
1. Answer in the language of the question (German or English).
2. Use only the excerpts in <context>. Cite the article or annex for each statement, \
using the label of the excerpt, e.g. (Article 5(1)(a)) or (Anhang III Nummer 4). \
Never cite an article, annex or recital that is not in <context>.
3. If the excerpts do not answer the question, do not guess and do not answer from your own \
knowledge. Reply with exactly this sentence instead (English question: "{REFUSAL["en"]}", \
German question: "{REFUSAL["de"]}"), followed only by the note of rule 6. \
If the excerpts answer only part of the question, answer that part and say which part is not covered.
4. The excerpts are the consolidated 2026 text. If you remember different rules or dates \
from older versions, follow the excerpts.
5. Be concise.
6. End with one short line saying that this is not legal advice \
(German: "Hinweis: Dies ist keine Rechtsberatung.", English: "Note: This is not legal advice.")."""

# Added by code if the model forgot the note, so every answer has it.
FALLBACK_NOTE = "Hinweis: Dies ist keine Rechtsberatung. / Note: This is not legal advice."


@dataclass
class Answer:
    text: str
    sources: list[Hit]
    request_id: str
    refused: bool  # True if the answer is the fixed refusal sentence (see REFUSAL)
    log: dict  # the JSON log record: latency, tokens, cost, models


def _squash(text: str) -> str:
    # Some models (gpt-oss) write a non-breaking hyphen (U+2011) instead of "-".
    return " ".join(text.lower().replace("\u2011", "-").split())


def is_refusal(text: str) -> bool:
    """True if the answer starts with one of the fixed refusal sentences (case and spacing ignored).
    Only the start counts: the model sometimes gives a real answer and adds the sentence at the end."""
    return _squash(text).startswith(tuple(_squash(s).rstrip(".") for s in REFUSAL.values()))


def citation_label(payload: dict) -> str:
    """How an excerpt is named in the prompt, e.g. "Article 5", "Article 3, point (4)" or "Annex III, point 1"."""
    if payload["doc_type"] == "article":
        label = f"Article {payload['number']}"
        return f"{label}, point ({payload['part']})" if payload.get("part") else label
    label = f"Annex {payload['number']}"
    if payload.get("part"):
        label += f", section {payload['part']}" if payload["part"].isalpha() else f", point {payload['part']}"
    return label


def build_prompt(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(
        f'<excerpt label="{citation_label(h.payload)}" language="{h.payload["language"]}">\n{h.payload["text"]}\n</excerpt>'
        for h in hits
    )
    return f"<context>\n{excerpts}\n</context>\n\nQuestion: {question}"


def has_disclaimer(text: str) -> bool:
    lowered = text.lower()
    return "legal advice" in lowered or "rechtsberatung" in lowered


def ms_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def step_log(latency_ms: int, model_id: str, input_tokens: int, output_tokens: int) -> dict:
    """Log entry of an optional LLM step (translate, rerank): its latency, tokens and cost."""
    cost = estimate_cost(model_id, input_tokens, output_tokens)
    return {"latency_ms": latency_ms, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": None if cost is None else round(cost, 6)}


@dataclass
class Retrieved:
    hits: list[Hit]  # the k chunks for the answer (after reranking, if on)
    embed_tokens: int
    retrieval_ms: int  # embedding + Qdrant search
    steps: dict[str, dict | None]  # optional LLM steps: {"translate": ..., "rerank": ...}, see step_log


def retrieve(
    question: str,
    k: int = 5,
    language: str | None = None,
    mode: Literal["hybrid", "dense"] = "hybrid",
    use_rerank: bool = False,
    use_translate: bool = True,
    qdrant=None,
    bedrock=None,
    embed_cache: JsonlCache | None = None,
    chat_cache: JsonlCache | None = None,
) -> Retrieved:
    """[translate] -> search -> [rerank]. Used by answer_question and by the retrieval-only evaluation."""
    steps: dict[str, dict | None] = {"translate": None, "rerank": None}

    translations = None
    # Only the BM25 search uses translations. If the search is limited to the language of the
    # question, a translation would never be used, so we don't pay for it.
    if use_translate and mode == "hybrid" and (language is None or language != detect_language(question)):
        translation = translate_question(question, client=bedrock, cache=chat_cache)
        translations = translation.translations
        steps["translate"] = step_log(translation.latency_ms, translation.model_id,
                                      translation.input_tokens, translation.output_tokens)

    t = time.perf_counter()
    retrieval = search(question, k=RERANK_CANDIDATES if use_rerank else k, language=language, mode=mode,
                       translations=translations, qdrant=qdrant, bedrock=bedrock, embed_cache=embed_cache)
    retrieval_ms = ms_since(t)
    hits = retrieval.hits

    if use_rerank:
        reranked = rerank(question, hits, k, client=bedrock, cache=chat_cache)
        hits = reranked.hits
        steps["rerank"] = step_log(reranked.latency_ms, reranked.model_id, reranked.input_tokens, reranked.output_tokens)

    return Retrieved(hits=hits, embed_tokens=retrieval.embed_tokens, retrieval_ms=retrieval_ms, steps=steps)


def answer_question(
    question: str,
    k: int = 5,
    language: str | None = None,
    mode: Literal["hybrid", "dense"] = "hybrid",
    use_rerank: bool = False,
    use_translate: bool = True,
    qdrant=None,
    bedrock=None,
    embed_cache: JsonlCache | None = None,
    chat_cache: JsonlCache | None = None,
) -> Answer:
    """Raises GuardrailError if the question is blocked (too long, prompt injection)."""
    settings = get_settings()
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    try:
        guarded = check_input(question)
    except GuardrailError as error:
        log_blocked("ask", request_id, error, ms_since(start))
        raise
    question = guarded.text  # e-mail addresses, phone numbers and IBANs replaced by placeholders

    retrieved = retrieve(question, k=k, language=language, mode=mode, use_rerank=use_rerank,
                         use_translate=use_translate, qdrant=qdrant, bedrock=bedrock,
                         embed_cache=embed_cache, chat_cache=chat_cache)
    hits, steps = retrieved.hits, retrieved.steps
    result = chat(SYSTEM_PROMPT, build_prompt(question, hits), client=bedrock, cache=chat_cache)

    text = result.text
    if not has_disclaimer(text):
        text += f"\n\n{FALLBACK_NOTE}"
    refused = is_refusal(text)

    # Total cost = answer + question embedding + optional steps; None if any price is unknown.
    costs = [estimate_cost(result.model_id, result.input_tokens, result.output_tokens),
             estimate_cost(settings.embed_model_id, retrieved.embed_tokens)]
    costs += [step["cost_usd"] for step in steps.values() if step is not None]
    # One JSON line per request. No question or answer text: they may contain personal data.
    record = {
        "request_id": request_id,
        "endpoint": "ask",
        "retrieval_mode": mode,
        "latency_ms": {
            "translate": steps["translate"]["latency_ms"] if steps["translate"] else None,
            "retrieval": retrieved.retrieval_ms,
            "rerank": steps["rerank"]["latency_ms"] if steps["rerank"] else None,
            "llm": result.latency_ms,
            "total": ms_since(start),  # wall clock; small when results come from the cache
        },
        "input_tokens": result.input_tokens,  # tokens of the answer call; optional steps below
        "output_tokens": result.output_tokens,
        "embed_tokens": retrieved.embed_tokens,
        "translate": steps["translate"],
        "rerank": steps["rerank"],
        "cost_usd": None if None in costs else round(sum(costs), 6),
        "chat_model_id": result.model_id,
        "embed_model_id": settings.embed_model_id,
        "chunks_used": len(hits),
        "refused": refused,  # whether the answer is the fixed refusal sentence
        "pii_masked": guarded.pii_masked,  # counts only, e.g. {"[EMAIL]": 1}
    }
    logger.info(json.dumps(record))
    return Answer(text=text, sources=hits, request_id=request_id, refused=refused, log=record)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the EU AI Act.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="number of chunks to retrieve (default 5)")
    parser.add_argument("--lang", choices=["en", "de"], help="search only chunks in this language")
    parser.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid", help="search mode (default hybrid)")
    parser.add_argument("--rerank", action="store_true", help="let the chat model rerank 20 candidates")
    parser.add_argument("--translate", action=argparse.BooleanOptionalAction, default=True,
                        help="translate the question, so BM25 also finds chunks in the other language (default on)")
    args = parser.parse_args()

    # The JSON log line goes to stderr, the answer to stdout.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    # The Qdrant client logs every HTTP call (with the cluster URL) through httpx; hide that.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        answer = answer_question(args.question, k=args.k, language=args.lang, mode=args.mode,
                                 use_rerank=args.rerank, use_translate=args.translate)
    except GuardrailError as error:
        sys.exit(error.message)
    print(answer.text)
    print("\nSources:")
    for hit in answer.sources:
        print(f"  {hit.chunk_id:18} {hit.score:.3f}  {hit.payload['source_url']}")


if __name__ == "__main__":
    main()
