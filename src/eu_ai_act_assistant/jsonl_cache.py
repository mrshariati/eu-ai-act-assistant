"""A file cache for question embeddings, so repeated evaluation runs don't pay for them twice.

One JSON object per line: {"key", "model_id", "kind", "text", "vector", "tokens"}. The file is
committed (eval/cache/embeddings.jsonl), so CI can run the retrieval evaluation without AWS.
New entries are appended at once, so an interrupted run keeps what it has already paid for.

The key (see embeddings.cache_key) is a hash of everything that changes the vector: model,
dimensions, kind and text. "tokens" is the token count of the original call, so cost reports
still show what a question costs without the cache.
"""

import json
from pathlib import Path

DEFAULT_PATH = Path("eval/cache/embeddings.jsonl")


class CacheMissError(RuntimeError):
    """A text is not in the cache and the cache is read-only (allow_new=False)."""


class EmbeddingCache:
    def __init__(self, path: Path = DEFAULT_PATH, allow_new: bool = True):
        self.path = path
        self.allow_new = allow_new  # False in CI tier 1: never call Bedrock, fail instead
        self.hits = 0
        self.misses = 0
        self.entries: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.entries[record["key"]] = record

    def get(self, key: str, text: str) -> dict | None:
        """The cached record, or None if the caller should compute and put() it."""
        record = self.entries.get(key)
        if record is not None:
            self.hits += 1
            return record
        if not self.allow_new:
            raise CacheMissError(
                f"No cached embedding for {text!r}. Run the evaluation locally once to fill "
                f"{self.path}, then commit the file."
            )
        self.misses += 1
        return None

    def put(self, key: str, record: dict) -> None:
        record = {"key": key, **record}
        self.entries[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
