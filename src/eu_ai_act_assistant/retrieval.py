"""Find the chunks that best match a question in Qdrant.

Two modes:
- "dense": Titan vector search only (the Day 1 baseline).
- "hybrid" (default): a dense search plus a BM25 sparse search per language, merged by Qdrant
  with Reciprocal Rank Fusion (RRF). BM25 finds exact words ("Article 113", "Hochrisiko"),
  dense search finds the same meaning in other words, RRF rewards chunks that rank high in either.
"""

import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from qdrant_client import QdrantClient, models

from eu_ai_act_assistant.config import get_settings
from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.embeddings import BM25_LANGUAGES, embed, embed_sparse

DENSE_VECTOR = "dense"  # name of the dense vector in the collection
SPARSE_VECTOR = "sparse"  # name of the BM25 sparse vector
CANDIDATES = 20  # how many chunks each single search (dense, sparse) passes to the fusion
# Extra results we fetch beyond k, so that chunks with the same score as the k-th one are
# all seen before we sort ties by chunk ID (see search).
TIE_MARGIN = 10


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
    score: float  # cosine similarity in "dense" mode; RRF fusion score in "hybrid" mode (only for ordering)
    payload: dict  # doc_type, number, part, title, chapter, language, ..., text


@dataclass
class RetrievalResult:
    hits: list[Hit]
    embed_tokens: int  # tokens of the embedded question, for cost tracking


def language_filter(language: str | None) -> models.Filter | None:
    if language is None:
        return None
    return models.Filter(must=[models.FieldCondition(key="language", match=models.MatchValue(value=language))])


def search(
    question: str,
    k: int = 5,
    language: str | None = None,
    mode: Literal["hybrid", "dense"] = "hybrid",
    translations: dict[str, str] | None = None,
    qdrant=None,
    bedrock=None,
    embed_cache: JsonlCache | None = None,
) -> RetrievalResult:
    """Return the k best chunks for the question.

    language: "en"/"de" searches only chunks in that language; None searches both.
    translations: the question in other languages, e.g. {"en": "..."} for a German question.
        BM25 only matches words of the same language, so the sparse search of each language
        uses the text in that language if we have it, else the original question.
    embed_cache: read the question vector from this cache if possible (evaluation runs).
    """
    qdrant = qdrant or get_qdrant_client()
    collection = get_settings().qdrant_collection
    dense = embed(question, kind="query", client=bedrock, cache=embed_cache)

    if mode == "dense":
        response = qdrant.query_points(
            collection_name=collection,
            query=dense.vector,
            using=DENSE_VECTOR,
            query_filter=language_filter(language),
            limit=k + TIE_MARGIN,
            with_payload=True,
        )
    else:
        # Dense search works across languages, so one prefetch covers all chunks.
        prefetch = [models.Prefetch(query=dense.vector, using=DENSE_VECTOR,
                                    filter=language_filter(language), limit=CANDIDATES)]
        # BM25 needs the stemmer of the chunk language: one sparse search per language.
        for lang in [language] if language else BM25_LANGUAGES:
            text = (translations or {}).get(lang, question)
            sparse = embed_sparse(text, kind="query", language=lang)
            if sparse.indices:  # empty if the text has only stopwords
                prefetch.append(models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE_VECTOR, filter=language_filter(lang), limit=CANDIDATES,
                ))
        response = qdrant.query_points(
            collection_name=collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k + TIE_MARGIN,
            with_payload=True,
        )

    hits = [Hit(chunk_id=p.payload["chunk_id"], score=p.score, payload=p.payload) for p in response.points]
    # RRF often gives several chunks exactly the same score, and Qdrant returns ties in any
    # order. Sorting ties by chunk ID makes the same question always give the same k chunks,
    # so evaluation runs are reproducible and cached answers can be reused.
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    return RetrievalResult(hits=hits[:k], embed_tokens=dense.tokens)
