"""Turn text into vectors: dense (Titan Text Embeddings V2 on Bedrock) and sparse (BM25).

`kind` says whether a text is a chunk ("passage") or a question ("query"). Titan ignores it,
but the e5 ONNX model (Day 3) needs the prefixes "passage: " and "query: ", so callers pass it now.

BM25 runs locally with fastembed. It needs the language, because English and German have
different stemmers ("Pflichten" -> "pflicht") and stopword lists.
"""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from fastembed import SparseTextEmbedding
from fastembed.common.utils import remove_non_alphanumeric

from eu_ai_act_assistant.config import get_bedrock_client, get_settings
from eu_ai_act_assistant.embedding_cache import EmbeddingCache

DIMENSIONS = 1024
BM25_LANGUAGES = {"en": "english", "de": "german"}  # our language code -> fastembed stemmer
DEFAULT_AVG_LEN = 256.0  # fastembed's default; ingest.index passes the real average of our chunks


@dataclass
class Embedding:
    vector: list[float]
    tokens: int  # input tokens, for cost tracking


def cache_key(model_id: str, kind: str, text: str) -> str:
    """Hash of everything that changes the vector, so a cached vector is never reused
    for another model, dimension, kind or text."""
    return hashlib.sha256(f"{model_id}|{DIMENSIONS}|{kind}|{text}".encode()).hexdigest()


def embed(text: str, kind: Literal["passage", "query"], client=None, cache: EmbeddingCache | None = None) -> Embedding:
    """Dense vector of a text. With a cache (used by the evaluation), a text that was
    embedded before is read from the cache file instead of calling Bedrock."""
    settings = get_settings()
    if settings.embed_provider != "bedrock":
        raise NotImplementedError(f"EMBED_PROVIDER={settings.embed_provider} is not supported yet")

    key = cache_key(settings.embed_model_id, kind, text)
    if cache is not None and (record := cache.get(key, text)) is not None:
        return Embedding(vector=record["vector"], tokens=record["tokens"])

    client = client or get_bedrock_client()
    response = client.invoke_model(
        modelId=settings.embed_model_id,
        body=json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True}),
    )
    body = json.loads(response["body"].read())
    embedding = Embedding(vector=body["embedding"], tokens=body["inputTextTokenCount"])
    if cache is not None:
        cache.put(key, {"model_id": settings.embed_model_id, "kind": kind, "text": text,
                        "vector": embedding.vector, "tokens": embedding.tokens})
    return embedding


@dataclass
class SparseVector:
    indices: list[int]  # one number per word stem (a hash of the stem)
    values: list[float]  # BM25 term-frequency weight; Qdrant adds the IDF part at search time


@lru_cache
def bm25_model(language: str, avg_len: float = DEFAULT_AVG_LEN) -> SparseTextEmbedding:
    # Loaded once per (language, avg_len). The first call downloads the stopword and stemmer files.
    return SparseTextEmbedding("Qdrant/bm25", language=BM25_LANGUAGES[language], avg_len=avg_len)


def bm25_length(text: str, language: str) -> int:
    """How many words BM25 counts in a text: punctuation and stopwords removed, the same steps
    fastembed uses for a passage. fastembed has no public function for this, so we call its
    tokenizer and its _stem method directly."""
    bm25 = bm25_model(language).model
    return len(bm25._stem(bm25.tokenizer.tokenize(remove_non_alphanumeric(text))))


def embed_sparse(
    text: str, kind: Literal["passage", "query"], language: str, avg_len: float = DEFAULT_AVG_LEN
) -> SparseVector:
    """BM25 vector of a text. Queries get weight 1 per word; passages get a weight that grows
    with how often a word occurs, but less for texts longer than avg_len (the average chunk
    length in words, see bm25_length). avg_len only matters for passages."""
    model = bm25_model(language, avg_len)
    result = next(model.query_embed(text) if kind == "query" else model.passage_embed([text]))
    return SparseVector(indices=result.indices.tolist(), values=result.values.tolist())
