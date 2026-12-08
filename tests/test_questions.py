"""Checks for the evaluation set eval/questions.jsonl, so a wrong edit fails before an eval run.

The chunks are built from the raw EUR-Lex files in data/raw/ (as ingest.chunk does), so the
test works without data/processed/ and without Qdrant.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import pytest

from ingest.chunk import build_chunks
from ingest.parse import parse_file

QUESTIONS = [json.loads(line) for line in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()]
TYPES = {"in_scope", "cross_language", "out_of_scope"}

# Facts the source text does not contain yet, with the reason. Remove an entry once fixed.
KNOWN_SOURCE_GAPS: dict[str, str] = {}


@lru_cache
def chunk_texts() -> dict[str, str]:
    texts = {}
    for language in ("en", "de"):
        for chunk in build_chunks(parse_file(Path(f"data/raw/ai_act_{language}.html")), language):
            texts[chunk.id] = chunk.text
    return texts


def squash(text: str) -> str:
    """Lower case without any whitespace, so "7 %" matches "7%"."""
    return re.sub(r"\s+", "", text.lower())


def test_ids_are_unique():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_question_is_well_formed(q):
    assert q["type"] in TYPES
    assert q["language"] in ("en", "de") and q["search_language"] in (None, "en", "de")
    if q["type"] == "out_of_scope":
        assert q["expected_chunks"] == [] and q["facts"] == []
    else:
        assert q["expected_chunks"] and q["facts"] and q["evidence"]
        assert all(fact and all(isinstance(v, str) and v for v in fact) for fact in q["facts"])
    if q["type"] == "cross_language":
        assert q["search_language"] not in (None, q["language"])


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["expected_chunks"]], ids=lambda q: q["id"])
def test_expected_chunks_exist_and_contain_the_facts(q):
    texts = chunk_texts()
    for chunk in q["expected_chunks"]:
        assert f"en-{chunk}" in texts and f"de-{chunk}" in texts, chunk
    if q["id"] in KNOWN_SOURCE_GAPS:
        pytest.xfail(KNOWN_SOURCE_GAPS[q["id"]])
    # At least one variant of each fact occurs in the English or German text of an expected chunk.
    source = squash(" ".join(texts[f"{lang}-{c}"] for c in q["expected_chunks"] for lang in ("en", "de")))
    for fact in q["facts"]:
        assert any(squash(v) in source for v in fact), fact
