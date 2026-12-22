"""Scoring for the evaluation (eval/run_eval.py): fact matching, citations and metrics.

Everything here is a pure function on text and dicts, so it is easy to unit-test.

Chunk IDs in eval/questions.jsonl have no language ("art-113", "annex-iii-4"), so the
English or German chunk counts. Citations are compared per document ("art-5", "annex-iii"),
because an answer cites "Annex III", not "Annex III, point 4".
"""

import re
from statistics import mean, quantiles

# --- Fact matching ----------------------------------------------------------------------

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "januar": 1, "februar": 2, "märz": 3, "maerz": 3, "mai": 5, "juni": 6, "juli": 7,
    "oktober": 10, "dezember": 12,
}
_MONTH = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"

# (pattern, function that returns (year, month, day) from the match)
DATE_PATTERNS = [
    # "2 December 2027", "2. Dezember 2027", "2nd December 2027"
    (re.compile(rf"\b(\d{{1,2}})(?:\.|st|nd|rd|th)?\s+{_MONTH}\s+(\d{{4}})\b", re.I),
     lambda m: (m[3], MONTHS[m[2].lower()], m[1])),
    # "December 2, 2027"
    (re.compile(rf"\b{_MONTH}\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I),
     lambda m: (m[3], MONTHS[m[1].lower()], m[2])),
    # "02.12.2027", "2.12.2027"
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"), lambda m: (m[3], m[2], m[1])),
    # "2027-12-02"
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), lambda m: (m[1], m[2], m[3])),
]


def normalize_dates(text: str) -> str:
    """Write every date we recognise as "2027-12-02", in English and German formats."""
    for pattern, parts in DATE_PATTERNS:
        def iso(match: re.Match) -> str:
            year, month, day = parts(match)
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        text = pattern.sub(iso, text)
    return text


def normalize(text: str) -> str:
    """Dates as ISO, lower case, typographic apostrophes as ', non-breaking hyphens (U+2011,
    used by gpt-oss) as -, no Markdown bold, and no whitespace at all (so "7 %" matches "7%"
    and "35 000 000" matches "35000000")."""
    text = normalize_dates(text.replace("**", "")).lower().replace("’", "'").replace("\u2011", "-")
    return re.sub(r"\s+", "", text)


def fact_found(variants: list[str], answer: str) -> bool:
    """A fact is found if any one of its accepted variants occurs in the answer."""
    answer_norm = normalize(answer)
    return any(normalize(v) in answer_norm for v in variants)


def missing_facts(facts: list[list[str]], answer: str) -> list[list[str]]:
    return [variants for variants in facts if not fact_found(variants, answer)]


# --- Citations ----------------------------------------------------------------------------

ARTICLE_RE = re.compile(r"\b(?:Article|Articles|Artikel|Art\.?)\s*(\d+[a-z]?)\b", re.I)
ANNEX_RE = re.compile(r"\b(?:Annex|Anhang|Anh\.)\s+([IVXLC]+)\b")
RECITAL_RE = re.compile(r"\b(?:Recital|Erwägungsgrund)\s+(\d+)\b", re.I)


def cited_documents(answer: str) -> set[str]:
    """Documents the answer cites: {"art-5", "annex-iii", "recital-12"}."""
    docs = {f"art-{n.lower()}" for n in ARTICLE_RE.findall(answer)}
    docs |= {f"annex-{n.lower()}" for n in ANNEX_RE.findall(answer)}
    docs |= {f"recital-{n}" for n in RECITAL_RE.findall(answer)}
    return docs


def without_language(chunk_id: str) -> str:
    """"en-annex-iii-4" -> "annex-iii-4"."""
    return chunk_id.split("-", 1)[1]


def document_of(chunk: str) -> str:
    """"annex-iii-4" -> "annex-iii", "art-5" -> "art-5" (input without language)."""
    parts = chunk.split("-")
    return "-".join(parts[:2])


# --- Scoring one question -----------------------------------------------------------------

def score_retrieval(question: dict, retrieved_chunk_ids: list[str]) -> dict:
    """hit: at least one expected chunk (any language) is among the retrieved chunks."""
    retrieved = [without_language(c) for c in retrieved_chunk_ids]
    expected = set(question["expected_chunks"])
    return {
        "retrieved": retrieved,
        "hit": bool(expected & set(retrieved)) if expected else None,
    }


def score_answer(question: dict, answer: str, refused: bool, retrieved_chunk_ids: list[str],
                 retrieved_texts: list[str]) -> dict:
    """correct: in scope -> not refused and all facts found; out of scope -> refused.
    citations_grounded: every cited document was retrieved or is mentioned in the retrieved
        text (a cross-reference such as "Article 3, point (49)" inside Article 73), i.e. no
        number was invented. None if nothing is cited.
    citation_correct: at least one cited document is an expected one (in-scope questions)."""
    retrieved_docs = {document_of(without_language(c)) for c in retrieved_chunk_ids}
    retrieved_docs |= {doc for text in retrieved_texts for doc in cited_documents(text)}
    expected_docs = {document_of(c) for c in question["expected_chunks"]}
    cited = cited_documents(answer)
    out_of_scope = question["type"] == "out_of_scope"
    missing = [] if out_of_scope else missing_facts(question["facts"], answer)
    return {
        "refused": refused,
        "correct": refused if out_of_scope else (not refused and not missing),
        "missing_facts": [variants[0] for variants in missing],
        "cited": sorted(cited),
        "citations_grounded": (cited <= retrieved_docs) if cited else None,
        "citation_correct": None if out_of_scope else bool(cited & expected_docs),
        "note_language_ok": note_in_language(answer, question["language"]),
    }


NOTE_MARKERS = {"en": "legal advice", "de": "rechtsberatung"}


def note_in_language(answer: str, language: str) -> bool:
    """The "not legal advice" note is in the language of the question (and present)."""
    return NOTE_MARKERS[language] in answer.lower()


# --- Metrics over all questions -----------------------------------------------------------

def _rate(values: list) -> tuple[float | None, int]:
    """(share of True values, number of values); None values (not applicable) are left out."""
    values = [v for v in values if v is not None]
    return (round(mean(values), 3) if values else None), len(values)


def percentile(values: list[float], p: int) -> float | None:
    """p-th percentile (p50 = median), interpolated; None for an empty list."""
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return round(quantiles(values, n=100, method="inclusive")[p - 1])


def aggregate(rows: list[dict]) -> dict:
    """Metrics for a run. Each row has "type" and the keys of score_retrieval and, in a
    full run, score_answer plus "cost_usd" and "latency_ms".
    metrics["counts"] says how many questions each rate is computed over (for the tolerance)."""
    answerable = [r for r in rows if r["type"] != "out_of_scope"]
    out_of_scope = [r for r in rows if r["type"] == "out_of_scope"]
    rates = {"recall_at_k": _rate([r["hit"] for r in answerable])}
    if "correct" in rows[0]:  # full run (not retrieval-only)
        rates |= {
            "answer_correctness": _rate([r["correct"] for r in answerable]),
            "citation_accuracy": _rate([r["citation_correct"] for r in answerable]),
            "citations_grounded": _rate([r["citations_grounded"] for r in rows]),
            "correct_refusal_rate": _rate([r["refused"] for r in out_of_scope]),
            "false_refusal_rate": _rate([r["refused"] for r in answerable]),
            "note_language_ok": _rate([r["note_language_ok"] for r in rows]),
        }
    metrics: dict = {"questions": len(rows)} | {name: value for name, (value, _) in rates.items()}
    if "correct" in rows[0]:
        costs = [r["cost_usd"] for r in rows]
        latencies = [r["latency_ms"] for r in rows]
        metrics |= {
            "cost_usd_per_question": None if None in costs else round(mean(costs), 6),
            "cost_usd_total": None if None in costs else round(sum(costs), 4),
            "latency_ms_p50": percentile(latencies, 50),
            "latency_ms_p95": percentile(latencies, 95),
        }
    metrics["counts"] = {name: n for name, (_, n) in rates.items()}
    return metrics


# --- Regression check against the baseline ------------------------------------------------

LOWER_IS_BETTER = {"false_refusal_rate", "false_prohibited_rate", "quote_problem_rate"}
# A missed prohibited practice is the worst error of the agent: no tolerance at all.
ZERO_TOLERANCE = {"prohibited_recall"}
TOLERANCE_SHARE = 0.04  # a rate may get worse by 4 % of its questions, but at least 1 question
COST_TOLERANCE = 0.20  # cost per question may rise by 20 %
REPORT_ONLY = {"latency_ms_p50", "latency_ms_p95", "cost_usd_total", "questions", "cases",
               "review_rate"}  # never fail


def allowed_drop(n: int) -> float:
    """How much a rate over n questions may get worse: 4 % of n questions, at least 1."""
    return max(1, round(TOLERANCE_SHARE * n)) / n


def compare_to_baseline(metrics: dict, baseline: dict) -> list[dict]:
    """One row per metric: baseline, now, allowed limit and whether it passes.
    A metric that is missing (None) in the run but set in the baseline fails."""
    rows = []
    for name, base in baseline.items():
        if name == "counts" or base is None:
            continue
        now = metrics.get(name)
        if name in REPORT_ONLY:
            rows.append({"metric": name, "baseline": base, "now": now, "limit": None, "ok": True})
            continue
        if name in ("cost_usd_per_question", "cost_usd_per_case"):
            limit = round(base * (1 + COST_TOLERANCE), 6)
            ok = now is not None and now <= limit
        elif name in LOWER_IS_BETTER:
            limit = round(base + allowed_drop(metrics["counts"][name]), 3)
            ok = now is not None and now <= limit
        else:
            drop = 0 if name in ZERO_TOLERANCE else allowed_drop(metrics["counts"][name])
            limit = round(base - drop, 3)
            ok = now is not None and now >= limit
        rows.append({"metric": name, "baseline": base, "now": now, "limit": limit, "ok": ok})
    return rows


# --- Risk-tier agent (eval/run_risk_eval.py) ----------------------------------------------

def score_risk_case(case: dict, possible: list[str], needs_review: bool | None, transparency: bool | None,
                    problems: list[str]) -> dict:
    """possible: the agent's possible tiers (one if settled), or ["blocked:<reason>"] if a guardrail
    stopped the request. expect_review / expect_transparency are None when a case does not test them.
    tier_ok: every tier the agent considers possible is acceptable (so "prohibited or high_risk"
        is wrong for a clearly prohibited system: the agent should have been sure).
    prohibited_caught: "prohibited" is among the possible tiers (then a person checks it)."""
    expected = case["expected_tiers"]
    return {
        "tier": possible[0] if len(possible) == 1 else "unclear",
        "possible_tiers": possible,
        "tier_ok": set(possible) <= set(expected),
        "prohibited_caught": ("prohibited" in possible) if expected == ["prohibited"] else None,
        "false_prohibited": ("prohibited" in possible) if "prohibited" not in expected else None,
        "review": needs_review,
        "review_ok": None if case["expect_review"] is None or needs_review is None else needs_review == case["expect_review"],
        "transparency_ok": (None if case["expect_transparency"] is None or transparency is None
                            else transparency == case["expect_transparency"]),
        "quote_problem": None if possible[0].startswith("blocked") else any(p.startswith("quote") for p in problems),
        "problems": problems,
    }


def aggregate_risk(rows: list[dict]) -> dict:
    """Metrics of a risk-tier run; same format as aggregate() (with "counts"), so the same
    baseline check works."""
    rates = {
        "tier_accuracy": _rate([r["tier_ok"] for r in rows]),
        "prohibited_recall": _rate([r["prohibited_caught"] for r in rows]),
        "false_prohibited_rate": _rate([r["false_prohibited"] for r in rows]),
        "review_correct": _rate([r["review_ok"] for r in rows]),
        "transparency_correct": _rate([r["transparency_ok"] for r in rows]),
        "quote_problem_rate": _rate([r["quote_problem"] for r in rows]),
        "review_rate": _rate([r["review"] for r in rows]),
    }
    assessed = [r for r in rows if r["cost_usd"] is not None]
    latencies = [r["latency_ms"] for r in rows if not r["tier"].startswith("blocked")]
    return ({"cases": len(rows)} | {name: value for name, (value, _) in rates.items()}
            | {"cost_usd_per_case": round(mean(r["cost_usd"] for r in assessed), 6) if assessed else None,
               "latency_ms_p50": percentile(latencies, 50), "latency_ms_p95": percentile(latencies, 95),
               "counts": {name: n for name, (_, n) in rates.items()}})
