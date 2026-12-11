"""Rerank retrieved chunks with the chat model (no Bedrock rerank model is on-demand in eu-north-1).

The search returns about 20 candidates. The chat model sees the question and a short excerpt
of each candidate, numbered [1]..[n], and replies with the numbers of the most relevant ones,
best first, e.g. "3, 1, 7". We keep the hits in that order. If the reply is unusable, the
search order is kept, so reranking can only reorder hits, never lose them.
"""

import re
from dataclasses import dataclass

from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.llm import chat
from eu_ai_act_assistant.retrieval import Hit

RERANK_CANDIDATES = 20  # chunks the search returns when reranking is on
EXCERPT_CHARS = 1000  # characters of each chunk shown to the reranker (heading + start of text)

SYSTEM_PROMPT = """You rank excerpts of the EU AI Act by how well they answer a question.
The question and the excerpts can be in German or English; judge the meaning, not the language.
Reply only with the numbers of the {k} most relevant excerpts, most relevant first, \
separated by commas, e.g. "3, 1, 7". No other text."""


@dataclass
class RerankResult:
    hits: list[Hit]
    input_tokens: int
    output_tokens: int
    model_id: str
    latency_ms: int


def build_prompt(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(f"[{i}] {h.payload['text'][:EXCERPT_CHARS]}" for i, h in enumerate(hits, start=1))
    return f"Question: {question}\n\nExcerpts:\n{excerpts}"


def parse_ranking(reply: str, n: int) -> list[int]:
    """Numbers from the reply as 0-based positions: only 1..n, each once, in reply order."""
    order: list[int] = []
    for number in re.findall(r"\d+", reply):
        position = int(number) - 1
        if 0 <= position < n and position not in order:
            order.append(position)
    return order


def rerank(question: str, hits: list[Hit], k: int, client=None, cache: JsonlCache | None = None) -> RerankResult:
    """Return the k most relevant hits. Positions the model did not name fill up the
    list in search order, so we always return min(k, len(hits)) hits."""
    result = chat(SYSTEM_PROMPT.format(k=k), build_prompt(question, hits), max_tokens=100, client=client, cache=cache)
    order = parse_ranking(result.text, len(hits))
    order += [i for i in range(len(hits)) if i not in order]
    return RerankResult(
        hits=[hits[i] for i in order[:k]],
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        model_id=result.model_id,
        latency_ms=result.latency_ms,
    )
