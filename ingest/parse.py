"""Parse the consolidated EUR-Lex HTML of the AI Act into articles and annexes.

The EUR-Lex HTML marks each article as <div class="eli-subdivision" id="art_5">,
each chapter as <div id="cpt_III"> and each annex as <div id="anx_III">.
We use these ids for the numbers, so the English and German texts give the same numbers.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

# Paragraphs that are headings or editorial markers, not legal text.
# "modref" are the "▼M1" / "▼B" markers that show which act changed a passage.
SKIP_CLASSES = {
    "modref",
    "title-article-norm",
    "stitle-article-norm",
    "title-annex-1",
    "title-annex-2",
    "footnote",
}


@dataclass
class Section:
    """One article or annex, as found in the HTML."""

    doc_type: str  # "article" or "annex"
    number: str  # "5", "4a", "III"
    title: str  # "Prohibited AI practices"
    heading: str  # "Article 5" / "Artikel 5" / "ANNEX III"
    chapter: str  # "CHAPTER II: PROHIBITED AI PRACTICES"; empty for annexes
    anchor: str  # the HTML id, e.g. "art_5", used for the source URL
    text: str  # the full body text
    # (part number, text) per top-level section or point, e.g. one per definition in Article 3.
    # chunk.py decides whether to use these parts or the whole text.
    parts: list[tuple[str, str]] = field(default_factory=list)


def clean(text: str) -> str:
    """Collapse all whitespace (including non-breaking spaces) to single spaces."""
    return " ".join(text.split())


def _classes(tag: Tag) -> set[str]:
    return set(tag.get("class") or [])


def _is_label(tag: Tag) -> bool:
    """Point labels such as "1. " or "(a) ", which stand in their own element."""
    if tag.name != "span":
        return False
    parent = tag.parent
    return "no-parag" in _classes(tag) or (
        parent is not None and "grid-list-column-1" in _classes(parent)
    )


# Tags that start a new line. Everything else (a, span, em, sup, ...) is inline text.
BLOCK_TAGS = {"div", "p", "table", "tbody", "tr", "td", "hr", "br", "col"}


def _is_footnote_ref(tag: Tag) -> bool:
    """A link to a footnote, e.g. "Council (<a id="src.E0001"><span class="superscript">1</span></a>)".
    The footnotes themselves are skipped (SKIP_CLASSES), so we drop the references too."""
    return tag.name == "a" and str(tag.get("id", "")).startswith("src.E")


def inline_text(tag: Tag) -> str:
    """Text of an inline element. EUR-Lex writes exponents as <span class="superscript">;
    we write them with "^", so "10<span class="superscript">25</span>" becomes "10^25"
    instead of the wrong number "1025"."""
    if _is_footnote_ref(tag):
        return ""
    if "superscript" in _classes(tag):
        return "^" + tag.get_text()
    text = ""
    for child in tag.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            text += str(child)
        elif isinstance(child, Tag):
            text += inline_text(child)
    return text


def element_text(root: Tag) -> str:
    """Turn an article or annex element (or one part of it) into readable plain text.

    We walk the HTML tree. Text and inline tags are collected into the current line;
    every block tag (div, p, ...) ends the line. EUR-Lex puts text both in <p> and
    directly in <div>, so we must not look at <p> only.
    A point label like "(a)" is put in front of the line that follows it.
    Each table row becomes one line with " | " between the cells.
    """
    if _classes(root) & SKIP_CLASSES:
        return ""
    lines: list[str] = []
    pending_label = ""

    def add_line(text: str) -> None:
        nonlocal pending_label
        # "( )" is what is left of a dropped footnote reference, see _is_footnote_ref.
        text = clean(re.sub(r"\s*\(\s*\)", "", text))
        if text:
            lines.append(pending_label + text)
            pending_label = ""

    def walk(tag: Tag) -> None:
        nonlocal pending_label
        buffer = ""  # inline text of the current line
        for child in tag.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                buffer += str(child)
            elif not isinstance(child, Tag) or _classes(child) & SKIP_CLASSES:
                continue
            elif _is_label(child):
                add_line(buffer)
                buffer = ""
                pending_label += clean(child.get_text()) + " "
            elif child.name == "tr":
                add_line(buffer)
                buffer = ""
                cells = [clean(td.get_text(" ")) for td in child.find_all("td")]
                add_line(" | ".join(c for c in cells if c))
            elif child.name in BLOCK_TAGS:
                add_line(buffer)
                buffer = ""
                walk(child)
            else:
                buffer += inline_text(child)
        add_line(buffer)

    walk(root)
    return "\n".join(lines)


def _chapter_of(tag: Tag) -> str:
    """Find the chapter around an article, e.g. "CHAPTER III: HIGH-RISK AI SYSTEMS"."""
    chapter_div = tag.find_parent("div", id=re.compile(r"^cpt_[IVXLC]+$"))
    if chapter_div is None:
        return ""
    label = chapter_div.find("p", class_="title-division-1", recursive=False)
    name = chapter_div.find("p", class_="title-division-2", recursive=False)
    parts = [clean(p.get_text(" ")) for p in (label, name) if p is not None]
    return ": ".join(parts)


def clean_title(text: str) -> str:
    """Like clean(), and drop a stray apostrophe at the end: the English EUR-Lex HTML
    has the typo "Subject matter'" as the title of Article 1."""
    return clean(text).rstrip("'")


def parse_article(div: Tag) -> Section:
    heading = div.find("p", class_="title-article-norm")
    title = div.find("p", class_="stitle-article-norm")
    return Section(
        doc_type="article",
        number=div["id"].removeprefix("art_"),
        title=clean_title(title.get_text(" ")) if title else "",
        heading=clean(heading.get_text(" ")) if heading else "",
        chapter=_chapter_of(div),
        anchor=div["id"],
        text=element_text(div),
        parts=split_parts(div),
    )


def _annex_title(div: Tag) -> str:
    """The annex title is usually in "title-annex-2". Annex X puts it in a
    second "title-annex-1" instead, and Annex XIV has no title at all."""
    sub = div.find("p", class_="title-annex-2")
    if sub is not None:
        return clean(sub.get_text(" "))
    titles = div.find_all("p", class_="title-annex-1")
    return clean(titles[1].get_text(" ")) if len(titles) > 1 else ""


def _part_number(label: str, fallback: int) -> str:
    """ "Section A. List ..." -> "A", "Abschnitt B — ..." -> "B", "1. Introduction" -> "1",
    "3. " -> "3", "(14a) " -> "14a" (inserted by an amendment). Falls back to a running count."""
    match = re.match(r"^(?:Section|Abschnitt)?\s*\(?([A-Z]|\d+[a-z]?)\b", label)
    return match.group(1) if match else str(fallback)


def split_parts(div: Tag) -> list[tuple[str, str]]:
    """Split an annex or article at its top-level section headings ("title-gr-seq-level-1").
    If it has none, split at its top-level numbered points instead.
    Text before the first split point (the introduction) goes into the first part."""
    children = [c for c in div.find_all(recursive=False) if isinstance(c, Tag)]
    headings = [c for c in children if "title-gr-seq-level-1" in _classes(c)]
    if headings:
        starts_part = lambda c: "title-gr-seq-level-1" in _classes(c)  # noqa: E731
    else:
        starts_part = lambda c: "grid-container" in _classes(c)  # noqa: E731

    groups: list[list[Tag]] = []  # each group: the elements of one part
    intro: list[Tag] = []
    previous_started_part = False
    for child in children:
        if starts_part(child):
            # Two headings in a row ("Section 1" + "Information to be provided ...")
            # belong to the same part. Two numbered points in a row do not.
            if headings and previous_started_part:
                groups[-1].append(child)
            else:
                groups.append([child])
            previous_started_part = True
            continue
        previous_started_part = False
        if groups:
            groups[-1].append(child)
        else:
            intro.append(child)

    parts = []
    for i, group in enumerate(groups, start=1):
        number = _part_number(clean(group[0].get_text(" ")), fallback=i)
        elements = (intro + group) if i == 1 else group
        text = "\n".join(t for t in (element_text(e) for e in elements) if t)
        parts.append((number, text))
    return parts


def parse_annex(div: Tag) -> Section:
    heading = div.find("p", class_="title-annex-1")
    return Section(
        doc_type="annex",
        number=div["id"].removeprefix("anx_"),
        title=_annex_title(div),
        heading=clean(heading.get_text(" ")) if heading else "",
        chapter="",
        anchor=div["id"],
        text=element_text(div),
        parts=split_parts(div),
    )


def parse_html(html: str) -> list[Section]:
    """Return all articles and annexes in document order."""
    soup = BeautifulSoup(html, "lxml")
    sections = [parse_article(d) for d in soup.find_all("div", id=re.compile(r"^art_\w+$"))]
    sections += [parse_annex(d) for d in soup.find_all("div", id=re.compile(r"^anx_[IVXLC]+$"))]
    return sections


def parse_file(path: Path) -> list[Section]:
    return parse_html(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    # Quick look: uv run python -m ingest.parse data/raw/ai_act_en.html
    import sys

    for s in parse_file(Path(sys.argv[1])):
        print(f"{s.doc_type:8} {s.number:5} {len(s.text):6} chars  parts={len(s.parts):2}  {s.title[:60]}")
