"""Tests for the evaluation scoring: tolerant fact matching, citations and metrics."""

import pytest

from eu_ai_act_assistant.evaluation import (
    aggregate, allowed_drop, cited_documents, compare_to_baseline, document_of, fact_found,
    missing_facts, normalize_dates, note_in_language, percentile, score_answer, score_retrieval,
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


IN_SCOPE = {"type": "in_scope", "language": "en", "expected_chunks": ["art-99"], "facts": [["35 000 000", "35,000,000"], ["7 %"]]}
OUT = {"type": "out_of_scope", "language": "en", "expected_chunks": [], "facts": []}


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
         "refused": False, "note_language_ok": True, "cost_usd": 0.001, "latency_ms": 1000},
        {"type": "in_scope", "hit": False, "correct": False, "citation_correct": False, "citations_grounded": None,
         "refused": True, "note_language_ok": False, "cost_usd": 0.001, "latency_ms": 3000},
        {"type": "out_of_scope", "hit": None, "correct": True, "citation_correct": None, "citations_grounded": None,
         "refused": True, "note_language_ok": True, "cost_usd": 0.002, "latency_ms": 2000},
    ]
    m = aggregate(rows)
    assert (m["recall_at_k"], m["answer_correctness"], m["citation_accuracy"]) == (0.5, 0.5, 0.5)
    assert (m["correct_refusal_rate"], m["false_refusal_rate"], m["citations_grounded"]) == (1.0, 0.5, 1.0)
    assert m["cost_usd_total"] == round(0.004, 4) and m["latency_ms_p50"] == 2000
    assert m["note_language_ok"] == 0.667
    assert m["counts"]["recall_at_k"] == 2 and m["counts"]["correct_refusal_rate"] == 1


def test_aggregate_retrieval_only():
    assert aggregate([{"type": "in_scope", "hit": True}, {"type": "out_of_scope", "hit": None}]) == {
        "questions": 2, "recall_at_k": 1.0, "counts": {"recall_at_k": 1}}


def test_note_must_be_in_the_language_of_the_question():
    assert note_in_language("… \n\nHinweis: Dies ist keine Rechtsberatung.", "de")
    assert not note_in_language("… \n\nNote: This is not legal advice.", "de")
    assert note_in_language("… Note: This is not legal advice.", "en")
    assert not note_in_language("No note at all.", "en")


def test_allowed_drop_is_four_percent_but_at_least_one_question():
    assert allowed_drop(48) == 2 / 48  # 4 % of 48 = 1.9 -> 2 questions
    assert allowed_drop(6) == 1 / 6  # 4 % of 6 = 0.24 -> at least 1 question


BASE = {"questions": 54, "recall_at_k": 0.9, "false_refusal_rate": 0.1, "cost_usd_per_question": 0.001,
        "latency_ms_p95": 9000, "counts": {"recall_at_k": 50, "false_refusal_rate": 50}}


def check(**now) -> dict:
    metrics = BASE | now
    return {r["metric"]: r["ok"] for r in compare_to_baseline(metrics, BASE)}


def test_small_drop_within_tolerance_passes():
    assert all(check(recall_at_k=0.86, false_refusal_rate=0.14, cost_usd_per_question=0.0012).values())


def test_drop_beyond_tolerance_fails():
    assert check(recall_at_k=0.85)["recall_at_k"] is False  # limit 0.9 - 2/50 = 0.86
    assert check(false_refusal_rate=0.15)["false_refusal_rate"] is False  # lower is better
    assert check(cost_usd_per_question=0.00121)["cost_usd_per_question"] is False  # +21 %


def test_latency_is_reported_but_never_fails():
    assert check(latency_ms_p95=50_000)["latency_ms_p95"] is True


def test_missing_metric_fails():
    assert check(recall_at_k=None)["recall_at_k"] is False


def test_non_breaking_hyphens_and_bold_do_not_matter():
    assert fact_found(["high-risk"], "Yes, it is high\u2011risk.")
    assert fact_found(["six months"], "at least **six** months")


# --- risk-tier agent ---------------------------------------------------------------------

from eu_ai_act_assistant.evaluation import aggregate_risk, score_risk_case

RISK_CASE = {"expected_tiers": ["prohibited"], "expect_review": True, "expect_transparency": None}


def risk_row(case, tier, review=True, transparency=False, problems=(), cost=0.01, latency=1000):
    possible = tier if isinstance(tier, list) else [tier]
    return score_risk_case(case, possible, review, transparency, list(problems)) | {"cost_usd": cost, "latency_ms": latency}


def test_score_risk_case():
    caught = risk_row(RISK_CASE, "prohibited")
    assert caught["tier_ok"] and caught["prohibited_caught"] and caught["review_ok"] and caught["false_prohibited"] is None
    missed = risk_row(RISK_CASE, "high_risk", review=False, problems=["quote not found in the legal text: 'x'"])
    assert not missed["tier_ok"] and missed["prohibited_caught"] is False and missed["review_ok"] is False
    assert missed["quote_problem"] is True
    minimal = {"expected_tiers": ["minimal"], "expect_review": False, "expect_transparency": False}
    assert risk_row(minimal, "prohibited")["false_prohibited"] is True
    blocked = risk_row({"expected_tiers": ["blocked:out_of_scope"], "expect_review": None, "expect_transparency": None},
                       "blocked:out_of_scope", review=None, transparency=None)
    assert blocked["tier_ok"] and blocked["quote_problem"] is None and blocked["review_ok"] is None
    unsure = risk_row(RISK_CASE, ["prohibited", "high_risk"])
    assert unsure["tier"] == "unclear" and not unsure["tier_ok"] and unsure["prohibited_caught"]
    vague = {"expected_tiers": ["high_risk", "minimal"], "expect_review": True, "expect_transparency": None}
    assert risk_row(vague, ["high_risk", "minimal"])["tier_ok"]


def test_aggregate_risk_and_baseline_direction():
    minimal = {"expected_tiers": ["minimal"], "expect_review": False, "expect_transparency": False}
    rows = [risk_row(RISK_CASE, "prohibited"), risk_row(minimal, "minimal", review=False),
            risk_row(minimal, "prohibited", problems=["quote not found in the legal text: 'x'"])]
    m = aggregate_risk(rows)
    assert (m["tier_accuracy"], m["prohibited_recall"], m["false_prohibited_rate"]) == (0.667, 1.0, 0.5)
    assert m["quote_problem_rate"] == 0.333 and m["counts"]["false_prohibited_rate"] == 2
    # with 2 cases, one more false "prohibited" is within the tolerance of 1 case ...
    rows_ = compare_to_baseline(m | {"false_prohibited_rate": 1.0}, m)
    assert next(r for r in rows_ if r["metric"] == "false_prohibited_rate")["ok"]
    # ... but a single missed prohibited practice always fails
    rows_ = compare_to_baseline(m | {"prohibited_recall": 0.667}, m | {"counts": m["counts"] | {"prohibited_recall": 3}})
    assert not next(r for r in rows_ if r["metric"] == "prohibited_recall")["ok"]
