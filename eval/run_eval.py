"""Run the evaluation set (eval/questions.jsonl) and write metrics to eval/results/.

Full run (retrieval + answers):     uv run python eval/run_eval.py
Retrieval only (no chat calls):     uv run python eval/run_eval.py --retrieval-only
Never call Bedrock (CI tier 1):     uv run python eval/run_eval.py --retrieval-only --offline
Other configurations:               --mode dense, --rerank, --translate, --model <chat model id>

Question embeddings and chat replies are cached in eval/cache/, so a repeated run only pays
for what changed (new questions, another prompt, other retrieved chunks, another model).
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from eu_ai_act_assistant import config
from eu_ai_act_assistant.answer import answer_question, retrieve
from eu_ai_act_assistant.evaluation import aggregate, score_answer, score_retrieval
from eu_ai_act_assistant.jsonl_cache import CHAT_PATH, EMBEDDINGS_PATH, JsonlCache

QUESTIONS_PATH = Path("eval/questions.jsonl")
RESULTS_DIR = Path("eval/results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers on eval/questions.jsonl.")
    parser.add_argument("--retrieval-only", action="store_true", help="only search, no answers (no chat calls)")
    parser.add_argument("--offline", action="store_true", help="use only the caches; fail instead of calling Bedrock")
    parser.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--model", help="chat model ID (default: CHAT_MODEL_ID from .env)")
    parser.add_argument("-k", type=int, default=5, help="chunks per question (default 5)")
    parser.add_argument("--ids", help="only these question IDs, comma-separated (e.g. en-01,de-01)")
    return parser.parse_args()


def config_name(args: argparse.Namespace, model_id: str) -> str:
    """Short name of the configuration, e.g. "hybrid+rerank_qwen3-235b-a22b-2507-v1-0"."""
    name = args.mode + ("+rerank" if args.rerank else "") + ("+translate" if args.translate else "")
    if args.retrieval_only:
        return name + "_retrieval-only"
    model = model_id.split(".", 1)[-1].replace(":", "-")
    return f"{name}_{model}"


def run_question(q: dict, args: argparse.Namespace, embed_cache: JsonlCache, chat_cache: JsonlCache) -> dict:
    options = dict(k=args.k, language=q["search_language"], mode=args.mode, use_rerank=args.rerank,
                   use_translate=args.translate, embed_cache=embed_cache, chat_cache=chat_cache)
    row = {"id": q["id"], "type": q["type"], "language": q["language"]}
    if args.retrieval_only:
        retrieved = retrieve(q["question"], **options)
        return row | score_retrieval(q, [h.chunk_id for h in retrieved.hits])

    answer = answer_question(q["question"], **options)
    chunk_ids = [h.chunk_id for h in answer.sources]
    latency = answer.log["latency_ms"]
    # Sum of the steps, not the wall clock: cached steps report their original latency.
    total_ms = sum(v for step, v in latency.items() if step != "total" and v is not None)
    return (row | score_retrieval(q, chunk_ids) | score_answer(q, answer.text, answer.refused, chunk_ids,
                                                          [h.payload["text"] for h in answer.sources])
            | {"cost_usd": answer.log["cost_usd"], "latency_ms": total_ms, "answer": answer.text})


def print_report(metrics: dict, rows: list[dict], name: str) -> None:
    print(f"\n=== {name} ===")
    for key, value in metrics.items():
        print(f"  {key:24} {value}")
    failed = [r for r in rows if r.get("hit") is False or r.get("correct") is False]
    if failed:
        print("\n  Failed questions:")
    for r in failed:
        reasons = []
        if r.get("hit") is False:
            reasons.append("expected chunk not retrieved")
        if r.get("correct") is False:
            if r["type"] == "out_of_scope":
                reasons.append("not refused")
            elif r["refused"]:
                reasons.append("refused")
            elif r["missing_facts"]:
                reasons.append(f"missing {r['missing_facts']}")
        if r.get("citations_grounded") is False:
            reasons.append(f"cited {r['cited']} not retrieved")
        print(f"    {r['id']:6} {'; '.join(reasons)}")


def main() -> None:
    args = parse_args()
    if args.model:
        # load_dotenv() does not override variables that are already set, so this wins over .env.
        os.environ["CHAT_MODEL_ID"] = args.model
        config.get_settings.cache_clear()
    settings = config.get_settings()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)  # hides per-request logs and httpx

    questions = [json.loads(line) for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()]
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    embed_cache = JsonlCache(EMBEDDINGS_PATH, allow_new=not args.offline)
    chat_cache = JsonlCache(CHAT_PATH, allow_new=not args.offline)
    name = config_name(args, settings.chat_model_id)

    start = time.perf_counter()
    rows = []
    for i, q in enumerate(questions, start=1):
        rows.append(run_question(q, args, embed_cache, chat_cache))
        print(f"\r  {i}/{len(questions)} questions", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    metrics = aggregate(rows)
    result = {
        "config": name,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chat_model_id": None if args.retrieval_only else settings.chat_model_id,
        "embed_model_id": settings.embed_model_id,
        "options": {"mode": args.mode, "rerank": args.rerank, "translate": args.translate, "k": args.k},
        "metrics": metrics,
        "cache": {"embed_hits": embed_cache.hits, "embed_misses": embed_cache.misses,
                  "chat_hits": chat_cache.hits, "chat_misses": chat_cache.misses},
        "run_seconds": round(time.perf_counter() - start),
        "rows": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{stamp}_{name}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_report(metrics, rows, name)
    print(f"\n  cache: {result['cache']}, {result['run_seconds']} s")
    print(f"  written: {out}")


if __name__ == "__main__":
    main()
