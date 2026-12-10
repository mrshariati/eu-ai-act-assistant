"""Turn text into vectors: dense (Titan V2 on Bedrock, or e5-small locally) and sparse (BM25).

EMBED_PROVIDER chooses the dense model. `kind` says whether a text is a chunk ("passage") or a
question ("query"): Titan ignores it, e5 was trained with the prefixes "passage: " and "query: ".
e5 reads only the first 512 tokens of a text; the rest of a long article is ignored.

BM25 runs locally with fastembed. It needs the language, because English and German have
different stemmers ("Pflichten" -> "pflicht") and stopword lists.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.common.utils import remove_non_alphanumeric

from eu_ai_act_assistant.config import E5_MODEL, get_bedrock_client, get_settings
from eu_ai_act_assistant.jsonl_cache import JsonlCache, make_key

DIMENSIONS = {"bedrock": 1024, "onnx": 384}  # vector length per EMBED_PROVIDER
BM25_LANGUAGES = {"en": "english", "de": "german"}  # our language code -> fastembed stemmer
DEFAULT_AVG_LEN = 256.0  # fastembed's default; ingest.index passes the real average of our chunks


@dataclass
class Embedding:
    vector: list[float]
    tokens: int  # input tokens, for cost tracking


def dimensions() -> int:
    """Vector length of the configured dense model."""
    return DIMENSIONS[get_settings().embed_provider]


@lru_cache
def e5_model() -> TextEmbedding:
    """The local e5 model, loaded once. The first call downloads about 470 MB from Hugging Face.
    fastembed does not know the small e5 model, so we describe it: the sentence vector is the
    average of the word vectors (mean pooling), scaled to length 1."""
    TextEmbedding.add_custom_model(E5_MODEL, pooling=PoolingType.MEAN, normalization=True,
                                   sources=ModelSource(hf=E5_MODEL), dim=DIMENSIONS["onnx"], model_file="onnx/model.onnx")
    return TextEmbedding(E5_MODEL)


def cache_key(model_id: str, kind: str, text: str) -> str:
    """Hash of everything that changes the vector, so a cached vector is never reused
    for another model, dimension, kind or text."""
    return make_key(model_id, str(dimensions()), kind, text)


def embed(text: str, kind: Literal["passage", "query"], client=None, cache: JsonlCache | None = None) -> Embedding:
    """Dense vector of a text. With a cache (used by the evaluation), a text that was
    embedded before is read from the cache file instead of calling the model."""
    settings = get_settings()
    key = cache_key(settings.embed_model_id, kind, text)
    if cache is not None and (record := cache.get(key, text)) is not None:
        return Embedding(vector=record["vector"], tokens=record["tokens"])

    if settings.embed_provider == "onnx":
        vector = next(iter(e5_model().embed([f"{kind}: {text}"])))
        embedding = Embedding(vector=vector.tolist(), tokens=0)  # local: no tokens to pay for
    else:
        client = client or get_bedrock_client()
        response = client.invoke_model(
            modelId=settings.embed_model_id,
            body=json.dumps({"inputText": text, "dimensions": dimensions(), "normalize": True}),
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
