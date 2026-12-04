"""Find the chunks that best match a question (dense vector search in Qdrant).

Day 1: dense search only. Day 2 adds BM25 sparse vectors, fusion and reranking.
"""

import uuid
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models

from eu_ai_act_assistant.config import get_settings
from eu_ai_act_assistant.embeddings import embed

DENSE_VECTOR = "dense"  # name of the dense vector in the collection


@lru_cache
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def point_id(chunk_id: str) -> str:
    """Qdrant needs a UUID or an integer as point ID. uuid5 always gives the same UUID
    for the same chunk ID, so re-indexing overwrites points instead of duplicating them."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


@dataclass
class Hit:
    chunk_id: str
    score: float
    payload: dict  # doc_type, number, part, title, chapter, language, ..., text


@dataclass
class RetrievalResult:
    hits: list[Hit]
    embed_tokens: int  # tokens of the embedded question, for cost tracking


def search(question: str, k: int = 5, language: str | None = None, qdrant=None, bedrock=None) -> RetrievalResult:
    """Return the k chunks closest to the question. `language` ("en"/"de") limits the search
    to one language; None searches both."""
    qdrant = qdrant or get_qdrant_client()
    query = embed(question, kind="query", client=bedrock)
    query_filter = None
    if language:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="language", match=models.MatchValue(value=language))]
        )
    response = qdrant.query_points(
        collection_name=get_settings().qdrant_collection,
        query=query.vector,
        using=DENSE_VECTOR,
        query_filter=query_filter,
        limit=k,
        with_payload=True,
    )
    hits = [Hit(chunk_id=p.payload["chunk_id"], score=p.score, payload=p.payload) for p in response.points]
    return RetrievalResult(hits=hits, embed_tokens=query.tokens)
