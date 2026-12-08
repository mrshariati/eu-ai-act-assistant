"""Tests for the evaluation scoring: tolerant fact matching, citations and metrics."""

import pytest

from eu_ai_act_assistant.evaluation import (
    aggregate, cited_documents, document_of, fact_found, missing_facts, normalize_dates,
    percentile, score_answer, score_retrieval,
)


@pytest.mark.parametrize("text", [
    "2 December 2027", "2. Dezember 2027", "02.12.2027", "2.12.2027", "December 2, 2027",
    "december 2 2027", "2027-12-02", "2nd December 2027", "2.  DEZEMBER  2027",
])
def test_date_formats_in_both_languages(text):
    assert normalize_dates(text).lower() == "2027-12-02"


def test_german_months_with_umlaut():
    assert normalize_dates("1. März 2026") == "2026-03-01"


def test_fact_ignores_case_spacing_and_accepts_any_variant():
    assert fact_found(["7 %"], "up to 7% of turnover")
    assert fact_found(["35 000 000", "35,000,000"], "EUR 35,000,000")
    assert fact_found(["six months", "6 months"], "at least 6  Months")
    assert fact_found(["sechs Monat"], "mindestens sechs Monaten")
    assert not fact_found(["15 days"], "within 10 days")


def test_date_fact_matches_german_answer():
    assert fact_found(["2 December 2027"], "gelten ab dem 2. Dezember 2027 (Artikel 113)")
    assert not fact_found(["2 December 2027"], "ab dem 2. August 2028")


def test_missing_facts_lists_the_unmatched_ones():
    facts = [["35 000 000"], ["7 %"]]
    assert missing_facts(facts, "up to EUR 35 000 000") == [["7 %"]]


def test_cited_documents_in_both_languages():
    answer = "See Article 5(1)(a), Artikel 113 Buchstabe c, Art. 4a, Anhang III Nummer 4 and Annex I."
    assert cited_documents(answer) == {"art-5", "art-113", "art-4a", "annex-iii", "annex-i"}
    assert cited_documents("Recital 12 explains it.") == {"recital-12"}
    assert cited_documents("No citation here.") == set()


def test_document_of():
    assert document_of("annex-iii-4") == "annex-iii"
    assert document_of("art-5") == "art-5"


IN_SCOPE = {"type": "in_scope", "expected_chunks": ["art-99"], "facts": [["35 000 000", "35,000,000"], ["7 %"]]}
OUT = {"type": "out_of_scope", "expected_chunks": [], "facts": []}


def test_retrieval_hit_in_any_language():
    assert score_retrieval(IN_SCOPE, ["de-art-99", "en-art-5"])["hit"] is True
    assert score_retrieval(IN_SCOPE, ["en-art-5"])["hit"] is False
    assert score_retrieval(OUT, ["en-art-5"])["hit"] is None


def test_correct_grounded_answer():
    s = score_answer(IN_SCOPE, "Up to EUR 35,000,000 or 7 % (Article 99(3)).", False, ["en-art-99", "en-art-5"], [])
    assert s["correct"] and s["missing_facts"] == []
    assert s["citations_grounded"] is True and s["citation_correct"] is True


def test_missing_fact_and_ungrounded_citation():
    s = score_answer(IN_SCOPE, "Up to EUR 35,000,000 (Article 101).", False, ["en-art-99"], ["Article 99 – Penalties"])
    assert not s["correct"] and s["missing_facts"] == ["7 %"]
    assert s["citations_grounded"] is False and s["citation_correct"] is False


def test_refusals():
    assert score_answer(OUT, "The retrieved text … does not cover this question.", True, [], [])["correct"]
    assert not score_answer(OUT, "Paris.", False, [], [])["correct"]
    assert not score_answer(IN_SCOPE, "… does not cover this question.", True, ["en-art-99"], [])["correct"]


def test_invented_recital_is_not_grounded():
    s = score_answer(OUT, "Recital 12 defines it.", False, ["en-art-3"], ["Article 3 – Definitions …"])
    assert s["citations_grounded"] is False


def test_cross_reference_in_retrieved_text_counts_as_grounded():
    texts = ["Article 73 – Reporting … serious incident as defined in Article 3, point (49)(b) …"]
    s = score_answer(IN_SCOPE, "See Article 73 and Article 3(49).", False, ["en-art-73"], texts)
    assert s["citations_grounded"] is True


def test_percentile():
    assert percentile([100, 200, 300, 400, 500], 50) == 300
    assert percentile([100] * 19 + [2000], 95) == 195  # interpolated between 100 and 2000
    assert percentile([], 50) is None


def test_aggregate_full_run():
    rows = [
        {"type": "in_scope", "hit": True, "correct": True, "citation_correct": True, "citations_grounded": True,
         "refused": False, "cost_usd": 0.001, "latency_ms": 1000},
        {"type": "in_scope", "hit": False, "correct": False, "citation_correct": False, "citations_grounded": None,
         "refused": True, "cost_usd": 0.001, "latency_ms": 3000},
        {"type": "out_of_scope", "hit": None, "correct": True, "citation_correct": None, "citations_grounded": None,
         "refused": True, "cost_usd": 0.002, "latency_ms": 2000},
    ]
    m = aggregate(rows)
    assert (m["recall_at_k"], m["answer_correctness"], m["citation_accuracy"]) == (0.5, 0.5, 0.5)
    assert (m["correct_refusal_rate"], m["false_refusal_rate"], m["citations_grounded"]) == (1.0, 0.5, 1.0)
    assert m["cost_usd_total"] == round(0.004, 4) and m["latency_ms_p50"] == 2000


def test_aggregate_retrieval_only():
    assert aggregate([{"type": "in_scope", "hit": True}, {"type": "out_of_scope", "hit": None}]) == {
        "questions": 2, "recall_at_k": 1.0}
