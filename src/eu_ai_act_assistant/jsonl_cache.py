"""A small file cache, so repeated evaluation runs don't pay twice for the same model call.

Two caches use it (both files are committed, so CI starts with them):
- eval/cache/embeddings.jsonl: question embeddings (embeddings.embed)
- eval/cache/chat.jsonl: chat model replies for answers, reranking and translation (llm.chat)

One JSON object per line, with a "key" and the stored result. New entries are appended at
once, so an interrupted run keeps what it has already paid for. The key is a hash of
everything that changes the result (model, prompt, text, ...), see make_key.

Stored results keep the original token counts and latency, so cost and latency reports
still show what a request costs without the cache.
"""

import hashlib
import json
from pathlib import Path

EMBEDDINGS_PATH = Path("eval/cache/embeddings.jsonl")
CHAT_PATH = Path("eval/cache/chat.jsonl")


def make_key(*parts: str) -> str:
    """SHA-256 of the parts joined by "|" (the format the first cache entries were written with)."""
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


class CacheMissError(RuntimeError):
    """A result is not in the cache and the cache is read-only (allow_new=False)."""


class JsonlCache:
    def __init__(self, path: Path, allow_new: bool = True):
        self.path = path
        self.allow_new = allow_new  # False with --offline (CI tier 1): never call Bedrock, fail instead
        self.hits = 0
        self.misses = 0
        self.entries: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.entries[record["key"]] = record

    def get(self, key: str, label: str) -> dict | None:
        """The cached record, or None if the caller should compute and put() it.
        `label` (e.g. the question) only makes the error message readable."""
        record = self.entries.get(key)
        if record is not None:
            self.hits += 1
            return record
        if not self.allow_new:
            raise CacheMissError(
                f"Not in {self.path}: {label[:80]!r}. Run the evaluation once without --offline "
                f"to fill the cache, then commit the file."
            )
        self.misses += 1
        return None

    def put(self, key: str, record: dict) -> None:
        record = {"key": key, **record}
        self.entries[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
