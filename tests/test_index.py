"""Tests for ingest.index with a fake Qdrant client (no network calls)."""

from unittest.mock import MagicMock

from qdrant_client import models

from eu_ai_act_assistant.retrieval import DENSE_VECTOR, SPARSE_VECTOR
from ingest.index import average_lengths, recreate_collection


def test_collection_has_dense_and_sparse_vectors_with_idf():
    qdrant = MagicMock()
    qdrant.collection_exists.return_value = False
    recreate_collection(qdrant, "test_collection")
    kwargs = qdrant.create_collection.call_args.kwargs
    assert kwargs["vectors_config"][DENSE_VECTOR].size == 1024
    assert kwargs["sparse_vectors_config"][SPARSE_VECTOR].modifier == models.Modifier.IDF


def test_existing_collection_is_replaced():
    qdrant = MagicMock()
    qdrant.collection_exists.return_value = True
    recreate_collection(qdrant, "test_collection")
    qdrant.delete_collection.assert_called_once_with("test_collection")


def test_average_lengths_per_language():
    chunks = [
        {"language": "en", "text": "risk management system"},  # 3 words
        {"language": "en", "text": "the provider"},  # 1 word ("the" is a stopword)
        {"language": "de", "text": "Pflichten der Anbieter"},  # 2 words ("der" is a stopword)
    ]
    assert average_lengths(chunks) == {"en": 2, "de": 2}
