"""Turn parsed articles and annexes into chunks with stable IDs and metadata.

One chunk = one article or one annex. The long annexes in SPLIT_ANNEXES become one
chunk per section or point (e.g. "en-annex-iii-1"), and Article 3 one chunk per
definition (e.g. "en-art-3-4" for "deployer"). Output: data/processed/chunks.jsonl,
one JSON object per line, so you can read the chunks before they are embedded.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ingest.parse import Section, parse_file

CELEX = "02024R1689-20260727"  # consolidated text of 27 July 2026
VERSION_DATE = "2026-07-27"
RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/chunks.jsonl")
LANGUAGES = ["en", "de"]

# Annexes that are much longer than the rest (5,000-8,000 characters). We split them by
# number rather than by length so that English and German get the same chunk IDs.
SPLIT_ANNEXES = {"I", "III", "IV", "VII", "X"}
# Article 3 has 70 unrelated definitions (17,000 characters). As one chunk, a question about
# a single definition did not find it.
SPLIT_ARTICLES = {"3"}


@dataclass
class Chunk:
    id: str  # stable ID, e.g. "en-art-5", "de-annex-iii-1"
    doc_type: str  # "article" or "annex" ("recital" later, maybe)
    number: str  # "5", "4a", "III"
    part: str | None  # section or point of a split annex or article, e.g. "1" or "A"; else None
    title: str
    chapter: str | None
    language: str
    version_date: str
    source_url: str
    text: str  # heading line + body; this is what we embed and show to the LLM


def source_url(language: str, anchor: str) -> str:
    """Link to the section in the consolidated text on EUR-Lex (#art_5 jumps to Article 5)."""
    return f"https://eur-lex.europa.eu/legal-content/{language.upper()}/TXT/HTML/?uri=CELEX:{CELEX}#{anchor}"


def chunk_id(language: str, doc_type: str, number: str, part: str | None = None) -> str:
    kind = "art" if doc_type == "article" else doc_type
    parts = [language, kind, number.lower()] + ([part.lower()] if part else [])
    return "-".join(parts)


def chunks_for_section(section: Section, language: str) -> list[Chunk]:
    # The heading line ("Article 5 – Prohibited AI practices") goes into the text,
    # so the embedding and the LLM both see which article a chunk is.
    header = " – ".join(x for x in (section.heading, section.title) if x)

    def make(part: str | None, body: str) -> Chunk:
        return Chunk(
            id=chunk_id(language, section.doc_type, section.number, part),
            doc_type=section.doc_type,
            number=section.number,
            part=part,
            title=section.title,
            chapter=section.chapter or None,
            language=language,
            version_date=VERSION_DATE,
            source_url=source_url(language, section.anchor),
            text=f"{header}\n{body}",
        )

    split = SPLIT_ANNEXES if section.doc_type == "annex" else SPLIT_ARTICLES
    if section.number in split:
        return [make(number, body) for number, body in section.parts]
    return [make(None, section.text)]


def build_chunks(sections: list[Section], language: str) -> list[Chunk]:
    chunks = [c for s in sections for c in chunks_for_section(s, language)]
    ids = [c.id for c in chunks]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate chunk IDs: {sorted(duplicates)}")
    return chunks


def main() -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for language in LANGUAGES:
            sections = parse_file(RAW_DIR / f"ai_act_{language}.html")
            chunks = build_chunks(sections, language)
            for chunk in chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            longest = max(chunks, key=lambda c: len(c.text))
            print(f"{language}: {len(chunks)} chunks, longest {longest.id} ({len(longest.text)} chars)")
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
