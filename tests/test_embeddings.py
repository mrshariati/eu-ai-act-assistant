"""Tests for the BM25 sparse vectors. fastembed runs locally, so no mocks are needed
(the first run downloads the small stemmer and stopword files)."""

from eu_ai_act_assistant.embeddings import bm25_length, embed_sparse


def test_query_has_weight_one_per_word():
    vector = embed_sparse("high-risk obligations", kind="query", language="en")
    assert len(vector.indices) == 3  # high, risk, oblig
    assert vector.values == [1.0, 1.0, 1.0]


def test_german_stemming_matches_inflected_forms():
    question = embed_sparse("Pflichten", kind="query", language="de")
    chunk = embed_sparse("Die Pflicht des Anbieters", kind="passage", language="de")
    assert set(question.indices) <= set(chunk.indices)


def test_stopwords_are_dropped():
    assert embed_sparse("the of and", kind="query", language="en").indices == []


def test_article_numbers_are_kept():
    with_number = embed_sparse("Article 113", kind="query", language="en")
    without = embed_sparse("Article", kind="query", language="en")
    assert len(with_number.indices) == len(without.indices) + 1


def test_repeated_word_gets_higher_passage_weight():
    vector = embed_sparse("risk risk risk management", kind="passage", language="en")
    weights = dict(zip(vector.indices, vector.values))
    risk = embed_sparse("risk", kind="query", language="en").indices[0]
    management = embed_sparse("management", kind="query", language="en").indices[0]
    assert weights[risk] > weights[management]


def test_bm25_length_skips_stopwords_and_punctuation():
    assert bm25_length("The provider of the system, and the deployer.", language="en") == 3


def test_longer_average_raises_passage_weights():
    # A chunk shorter than the average gets more weight per word than the same chunk
    # measured against a smaller average.
    text = "risk management system for providers"
    short_avg = embed_sparse(text, kind="passage", language="en", avg_len=2)
    long_avg = embed_sparse(text, kind="passage", language="en", avg_len=400)
    assert all(a < b for a, b in zip(short_avg.values, long_avg.values))
