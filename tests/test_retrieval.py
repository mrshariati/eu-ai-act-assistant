"""Tests for retrieval.search with fake Bedrock and Qdrant clients (no network calls)."""

from qdrant_client import models

from eu_ai_act_assistant.embeddings import embed_sparse
from eu_ai_act_assistant.retrieval import CANDIDATES, DENSE_VECTOR, SPARSE_VECTOR, TIE_MARGIN, search
from tests.test_answer import ART_5, fake_bedrock, fake_qdrant


def run_search(**kwargs):
    qdrant = fake_qdrant([ART_5])
    result = search("When do the obligations apply?", qdrant=qdrant, bedrock=fake_bedrock([]), **kwargs)
    return result, qdrant.query_points.call_args.kwargs


def test_hybrid_fuses_dense_and_one_bm25_search_per_language():
    result, kwargs = run_search(k=5)
    assert isinstance(kwargs["query"], models.FusionQuery) and kwargs["query"].fusion == models.Fusion.RRF
    assert kwargs["limit"] == 5 + TIE_MARGIN
    dense, *sparse = kwargs["prefetch"]
    assert dense.using == DENSE_VECTOR and dense.filter is None and dense.limit == CANDIDATES
    assert [p.using for p in sparse] == [SPARSE_VECTOR, SPARSE_VECTOR]
    assert [p.filter.must[0].match.value for p in sparse] == ["en", "de"]
    assert result.hits[0].chunk_id == "en-art-5" and result.embed_tokens == 7


def test_language_limits_every_search():
    _, kwargs = run_search(language="de")
    assert len(kwargs["prefetch"]) == 2  # dense + BM25 German
    assert all(p.filter.must[0].match.value == "de" for p in kwargs["prefetch"])


def test_translation_is_used_for_that_languages_bm25():
    _, kwargs = run_search(translations={"de": "Ab wann gelten die Pflichten?"})
    german = kwargs["prefetch"][2]
    expected = embed_sparse("Ab wann gelten die Pflichten?", kind="query", language="de")
    assert german.query.indices == expected.indices


def test_stopword_only_question_skips_bm25():
    qdrant = fake_qdrant([ART_5])
    search("the of and", qdrant=qdrant, bedrock=fake_bedrock([]), language="en")
    assert len(qdrant.query_points.call_args.kwargs["prefetch"]) == 1  # dense only


def test_dense_mode_is_the_day_1_search():
    _, kwargs = run_search(mode="dense", language="en", k=3)
    assert kwargs["using"] == DENSE_VECTOR and "prefetch" not in kwargs
    assert kwargs["query_filter"].must[0].match.value == "en" and kwargs["limit"] == 3 + TIE_MARGIN


def test_ties_are_sorted_by_chunk_id_and_cut_to_k():
    from types import SimpleNamespace
    from eu_ai_act_assistant.retrieval import TIE_MARGIN
    qdrant = fake_qdrant([])
    points = [SimpleNamespace(score=s, payload={"chunk_id": c}) for s, c in
              [(0.5, "en-art-9"), (0.3, "en-art-2"), (0.5, "en-art-1"), (0.3, "de-art-2")]]
    qdrant.query_points.return_value = SimpleNamespace(points=points)
    hits = search("q", k=3, qdrant=qdrant, bedrock=fake_bedrock([])).hits
    assert [h.chunk_id for h in hits] == ["en-art-1", "en-art-9", "de-art-2"]
    assert qdrant.query_points.call_args.kwargs["limit"] == 3 + TIE_MARGIN
