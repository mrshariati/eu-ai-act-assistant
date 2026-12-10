"""Tests for ingest/parse.py and ingest/chunk.py.

The small HTML below copies the structures we found in the real EUR-Lex file.
The last tests run on the real EN and DE files in data/raw/.
"""

from pathlib import Path

import pytest

from ingest.chunk import SPLIT_ANNEXES, build_chunks, chunk_id
from ingest.parse import parse_file, parse_html

FIXTURE = """
<html><body>
<div id="cpt_II">
  <p class="title-division-1">CHAPTER&nbsp;II</p>
  <p class="title-division-2">PROHIBITED AI PRACTICES</p>
  <div class="eli-subdivision" id="art_5">
    <p class="title-article-norm">Article 5</p>
    <div class="eli-title"><p class="stitle-article-norm">Prohibited AI practices</p></div>
    <div class="norm">
      <span class="no-parag">1.  </span>
      <div class="norm inline-element">
        <p class="norm inline-element">The following AI practices shall be prohibited:</p>
        <div class="grid-container grid-list">
          <div class="list grid-list-column-1"><span>(a) </span></div>
          <div class="grid-list-column-2"><p class="norm">subliminal techniques, see <a href="#">Article 6</a>;</p></div>
        </div>
        <p class="modref"><a href="#">▼M1</a></p>
        <div class="grid-container grid-list">
          <div class="list grid-list-column-1"><span>(ba) </span></div>
          <div class="grid-list-column-2"><div class="list">intimate images without consent;</div></div>
        </div>
      </div>
    </div>
    <div class="norm">
      <span class="no-parag">2.  </span>
      <div class="norm inline-element">Text directly inside a div.</div>
    </div>
  </div>
</div>
<div id="anx_III">
  <p class="title-annex-1">ANNEX III</p>
  <p class="title-annex-2">High-risk AI systems referred to in Article 6(2)</p>
  <p class="norm">High-risk AI systems are listed in the following areas:</p>
  <div class="grid-container grid-list">
    <div class="list grid-list-column-1"><span>1. </span></div>
    <div class="grid-list-column-2"><p class="norm">Biometrics</p></div>
  </div>
  <div class="grid-container grid-list">
    <div class="list grid-list-column-1"><span>2. </span></div>
    <div class="grid-list-column-2"><p class="norm">Critical infrastructure</p></div>
  </div>
</div>
<div id="anx_X">
  <p class="title-annex-1">ANNEX X</p>
  <p class="title-annex-1">Union legislative acts on large-scale IT systems</p>
  <p class="title-gr-seq-level-1">1. Schengen Information System</p>
  <p class="norm">Regulation (EU) 2018/1860</p>
  <p class="title-gr-seq-level-1">2. Visa Information System</p>
  <p class="norm">Regulation (EU) 2021/1133</p>
</div>
<div id="anx_XIV">
  <p class="title-annex-1">ANNEX&nbsp;XIV</p>
  <table><tbody>
    <tr><td><p class="tbl-norm">AIP 0102</p></td><td><p class="tbl-norm">AI systems under Annex I</p></td></tr>
  </tbody></table>
</div>
</body></html>
"""


@pytest.fixture
def sections():
    return {(s.doc_type, s.number): s for s in parse_html(FIXTURE)}


def test_article_metadata(sections):
    art = sections[("article", "5")]
    assert art.heading == "Article 5"
    assert art.title == "Prohibited AI practices"
    assert art.chapter == "CHAPTER II: PROHIBITED AI PRACTICES"  # &nbsp; is cleaned up
    assert art.anchor == "art_5"


def test_article_text_keeps_point_labels(sections):
    lines = sections[("article", "5")].text.split("\n")
    assert lines[0] == "1. The following AI practices shall be prohibited:"
    assert lines[1] == "(a) subliminal techniques, see Article 6;"  # inline link stays in the line


def test_text_directly_in_div_is_kept(sections):
    text = sections[("article", "5")].text
    assert "(ba) intimate images without consent;" in text
    assert "2. Text directly inside a div." in text


def test_amendment_markers_and_headings_are_removed(sections):
    text = sections[("article", "5")].text
    assert "▼" not in text
    assert "Article 5" not in text.split("\n")[0]  # the heading is metadata, not body text


def test_annex_split_by_points_with_intro_in_first_part(sections):
    annex = sections[("annex", "III")]
    assert annex.title == "High-risk AI systems referred to in Article 6(2)"
    assert [n for n, _ in annex.parts] == ["1", "2"]
    first = annex.parts[0][1]
    assert first.startswith("High-risk AI systems are listed")
    assert "1. Biometrics" in first
    assert annex.parts[1][1] == "2. Critical infrastructure"


def test_annex_split_by_section_headings_and_title_quirk(sections):
    annex = sections[("annex", "X")]
    assert annex.title == "Union legislative acts on large-scale IT systems"
    assert [n for n, _ in annex.parts] == ["1", "2"]
    assert annex.parts[1][1] == "2. Visa Information System\nRegulation (EU) 2021/1133"


def test_table_rows_become_lines(sections):
    annex = sections[("annex", "XIV")]
    assert annex.heading == "ANNEX XIV"
    assert annex.title == ""
    assert annex.text == "AIP 0102 | AI systems under Annex I"


def test_chunk_ids():
    assert chunk_id("en", "article", "4a") == "en-art-4a"
    assert chunk_id("de", "annex", "III") == "de-annex-iii"
    assert chunk_id("de", "annex", "I", "A") == "de-annex-i-a"


def test_chunks_from_fixture():
    chunks = {c.id: c for c in build_chunks(parse_html(FIXTURE), "en")}
    assert set(chunks) == {"en-art-5", "en-annex-iii-1", "en-annex-iii-2", "en-annex-x-1", "en-annex-x-2", "en-annex-xiv"}
    art = chunks["en-art-5"]
    assert art.text.startswith("Article 5 – Prohibited AI practices\n1. ")
    assert art.source_url.endswith("CELEX:02024R1689-20260727#art_5")
    assert art.part is None
    point = chunks["en-annex-iii-2"]
    assert (point.number, point.part, point.chapter) == ("III", "2", None)
    assert point.text == "ANNEX III – High-risk AI systems referred to in Article 6(2)\n2. Critical infrastructure"


# --- The real files -------------------------------------------------------------

RAW = Path("data/raw")


@pytest.fixture(scope="module")
def real_chunks():
    return {lang: build_chunks(parse_file(RAW / f"ai_act_{lang}.html"), lang) for lang in ("en", "de")}


def test_real_files_have_all_articles_and_annexes(real_chunks):
    for chunks in real_chunks.values():
        articles = {c.number for c in chunks if c.doc_type == "article"}
        annexes = {c.number for c in chunks if c.doc_type == "annex"}
        assert len(articles) == 119  # 113 original articles + 6 inserted by Regulation 2026/1744
        assert {"1", "4a", "5", "50", "75a", "113"} <= articles
        assert len(annexes) == 14
        assert SPLIT_ANNEXES <= annexes


def test_real_files_give_same_ids_in_both_languages(real_chunks):
    en_ids = {c.id.removeprefix("en-") for c in real_chunks["en"]}
    de_ids = {c.id.removeprefix("de-") for c in real_chunks["de"]}
    assert en_ids == de_ids


def test_real_chunks_are_clean(real_chunks):
    for chunks in real_chunks.values():
        for c in chunks:
            assert "▼" not in c.text, c.id
            assert len(c.text) > 50, c.id  # no empty chunks
            assert c.chapter or c.doc_type == "annex", c.id


def test_real_article_5_text(real_chunks):
    en = {c.id: c for c in real_chunks["en"]}
    de = {c.id: c for c in real_chunks["de"]}
    assert en["en-art-5"].text.startswith("Article 5 – Prohibited AI practices\n1. The following AI practices")
    assert de["de-art-5"].text.startswith("Artikel 5 – Verbotene Praktiken im KI-Bereich\n(1) Folgende Praktiken")
    assert en["en-annex-iii-1"].text.split("\n")[2].startswith("1. Biometrics")


def test_superscript_is_written_with_caret():
    html = ('<div class="eli-subdivision" id="art_51"><p class="title-article-norm">Article 51</p>'
            '<p class="norm">greater than 10<span class="superscript">25</span>.</p></div>')
    assert parse_html(html)[0].text == "greater than 10^25."


def test_stray_apostrophe_at_end_of_title_is_removed():
    html = ('<div class="eli-subdivision" id="art_1"><p class="title-article-norm">Article 1</p>'
            '<div class="eli-title"><p class="stitle-article-norm">Subject matter\'</p></div>'
            '<p class="norm">Text.</p></div>')
    assert parse_html(html)[0].title == "Subject matter"


def test_real_article_51_keeps_the_exponent(real_chunks):
    en = {c.id: c for c in real_chunks["en"]}
    de = {c.id: c for c in real_chunks["de"]}
    assert "greater than 10^25" in en["en-art-51"].text
    assert "mehr als 10^25" in de["de-art-51"].text
    assert en["en-art-1"].title == "Subject matter"


def test_footnote_references_are_dropped():
    html = ('<div class="eli-subdivision" id="art_40"><p class="title-article-norm">Article 40</p>'
            '<p class="norm">of the Council\xa0(<a href="#E0001" id="src.E0001">\n'
            '<span class="superscript">1</span>\n</a>) and without delay</p></div>')
    assert parse_html(html)[0].text == "of the Council and without delay"


def test_real_files_have_no_footnote_references_left(real_chunks):
    for chunks in real_chunks.values():
        for c in chunks:
            assert "( ^" not in c.text and "()" not in c.text, c.id
            assert "^" not in c.text or c.id.endswith("-art-51"), c.id  # the only real exponent


def test_article_3_has_one_chunk_per_definition(real_chunks):
    for lang, word in (("en", "‘deployer’"), ("de", "„Betreiber“")):
        parts = {c.part: c for c in real_chunks[lang] if c.doc_type == "article" and c.number == "3"}
        assert len(parts) == 70 and {"1", "14a", "14b", "68"} <= set(parts)  # 14a, 14b: inserted by the amendment
        assert parts["4"].id == f"{lang}-art-3-4" and word in parts["4"].text
