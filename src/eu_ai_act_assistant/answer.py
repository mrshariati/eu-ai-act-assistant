"""Answer a question about the AI Act: retrieve chunks, ask the chat model, log the request.

CLI:  uv run python -m eu_ai_act_assistant.answer "Was ist nach Artikel 5 verboten?"
"""

import argparse
import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass

from eu_ai_act_assistant.config import estimate_cost, get_settings
from eu_ai_act_assistant.llm import chat
from eu_ai_act_assistant.retrieval import Hit, search

logger = logging.getLogger("eu_ai_act_assistant.requests")

SYSTEM_PROMPT = """You answer questions about the EU AI Act: Regulation (EU) 2024/1689 \
as amended by Regulation (EU) 2026/1744, consolidated version of 27 July 2026.

Rules:
1. Answer in the language of the question (German or English).
2. Use only the excerpts in <context>. Cite the article or annex for each statement, \
using the label of the excerpt, e.g. (Article 5(1)(a)) or (Anhang III Nummer 4). \
Never cite an article, annex or recital that is not in <context>.
3. If the excerpts do not answer the question, say so clearly and do not guess.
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


def citation_label(payload: dict) -> str:
    """How an excerpt is named in the prompt, e.g. "Article 5" or "Annex III, point 1"."""
    if payload["doc_type"] == "article":
        return f"Article {payload['number']}"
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


def answer_question(question: str, k: int = 5, language: str | None = None, qdrant=None, bedrock=None) -> Answer:
    settings = get_settings()
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    retrieval = search(question, k=k, language=language, qdrant=qdrant, bedrock=bedrock)
    after_retrieval = time.perf_counter()

    result = chat(SYSTEM_PROMPT, build_prompt(question, retrieval.hits), client=bedrock)
    end = time.perf_counter()

    text = result.text
    if not has_disclaimer(text):
        text += f"\n\n{FALLBACK_NOTE}"

    chat_cost = estimate_cost(result.model_id, result.input_tokens, result.output_tokens)
    embed_cost = estimate_cost(settings.embed_model_id, retrieval.embed_tokens)
    # One JSON line per request. No question or answer text: they may contain personal data.
    logger.info(json.dumps({
        "request_id": request_id,
        "latency_ms": {
            "retrieval": round((after_retrieval - start) * 1000),
            "llm": round((end - after_retrieval) * 1000),
            "total": round((end - start) * 1000),
        },
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "embed_tokens": retrieval.embed_tokens,
        "cost_usd": None if chat_cost is None or embed_cost is None else round(chat_cost + embed_cost, 6),
        "chat_model_id": result.model_id,
        "embed_model_id": settings.embed_model_id,
        "chunks_used": len(retrieval.hits),
    }))
    return Answer(text=text, sources=retrieval.hits, request_id=request_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the EU AI Act.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="number of chunks to retrieve (default 5)")
    parser.add_argument("--lang", choices=["en", "de"], help="search only chunks in this language")
    args = parser.parse_args()

    # The JSON log line goes to stderr, the answer to stdout.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    # The Qdrant client logs every HTTP call (with the cluster URL) through httpx; hide that.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    answer = answer_question(args.question, k=args.k, language=args.lang)
    print(answer.text)
    print("\nSources:")
    for hit in answer.sources:
        print(f"  {hit.chunk_id:18} {hit.score:.3f}  {hit.payload['source_url']}")


if __name__ == "__main__":
    main()
