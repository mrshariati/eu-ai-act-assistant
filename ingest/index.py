"""Embed all chunks and upload them to Qdrant.

Run after ingest.chunk:  uv run python -m ingest.index
The collection is deleted and created again each time, so it always matches chunks.jsonl.
Each point has two named vectors: "dense" (Titan, or e5 with EMBED_PROVIDER=onnx) and "sparse" (BM25, for hybrid search).
"""

import json
import time
from statistics import mean

from qdrant_client import models

from eu_ai_act_assistant.config import get_settings, estimate_cost
from eu_ai_act_assistant.embeddings import bm25_length, dimensions, embed, embed_sparse
from eu_ai_act_assistant.retrieval import DENSE_VECTOR, SPARSE_VECTOR, get_qdrant_client, point_id
from ingest.chunk import OUT_FILE as CHUNKS_FILE

BATCH_SIZE = 32  # points per upload request
INDEXED_FIELDS = ["language", "doc_type", "number"]  # fields we filter on


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def recreate_collection(qdrant, name: str) -> None:
    if qdrant.collection_exists(name):
        qdrant.delete_collection(name)
    qdrant.create_collection(
        collection_name=name,
        # Named vector "dense". Titan and e5 vectors are normalized, so cosine = dot product.
        vectors_config={DENSE_VECTOR: models.VectorParams(size=dimensions(), distance=models.Distance.COSINE)},
        # BM25 vectors from fastembed hold only the term-frequency part. modifier=IDF makes Qdrant
        # add the IDF part (rare words count more), computed from all points in the collection.
        sparse_vectors_config={SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Qdrant Cloud can refuse filters on fields without an index.
    for field in INDEXED_FIELDS:
        qdrant.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)


def average_lengths(chunks: list[dict]) -> dict[str, float]:
    """Average BM25 length (words without stopwords) of the chunks, per language."""
    languages = {c["language"] for c in chunks}
    return {lang: mean(bm25_length(c["text"], lang) for c in chunks if c["language"] == lang) for lang in languages}


def main() -> None:
    settings = get_settings()
    qdrant = get_qdrant_client()
    chunks = load_chunks()
    avg_lens = average_lengths(chunks)
    print("Average BM25 length:", {lang: round(n) for lang, n in sorted(avg_lens.items())})
    recreate_collection(qdrant, settings.qdrant_collection)

    start = time.perf_counter()
    total_tokens = 0
    points: list[models.PointStruct] = []
    for i, chunk in enumerate(chunks, start=1):
        embedding = embed(chunk["text"], kind="passage")
        total_tokens += embedding.tokens
        sparse = embed_sparse(chunk["text"], kind="passage", language=chunk["language"],
                              avg_len=avg_lens[chunk["language"]])
        vectors = {
            DENSE_VECTOR: embedding.vector,
            SPARSE_VECTOR: models.SparseVector(indices=sparse.indices, values=sparse.values),
        }
        payload = {k: v for k, v in chunk.items() if k != "id"} | {"chunk_id": chunk["id"]}
        points.append(models.PointStruct(id=point_id(chunk["id"]), vector=vectors, payload=payload))
        if len(points) == BATCH_SIZE or i == len(chunks):
            qdrant.upsert(settings.qdrant_collection, points=points)
            points = []
            print(f"  {i}/{len(chunks)} chunks indexed")

    count = qdrant.count(settings.qdrant_collection).count
    cost = estimate_cost(settings.embed_model_id, total_tokens)
    cost_text = f"${cost:.4f}" if cost is not None else "unknown"
    print(f"Collection {settings.qdrant_collection}: {count} points, {total_tokens} tokens, "
          f"cost {cost_text}, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
