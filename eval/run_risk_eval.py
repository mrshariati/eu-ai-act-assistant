"""Evaluate the risk-tier agent on eval/risk_cases.jsonl and write metrics to eval/results/.

Full run:              uv run python eval/run_risk_eval.py
Only the cache:        add --offline   (fails instead of calling Bedrock)
Regression check (CI): add --check-baseline
Accept the numbers:    add --update-baseline  (then commit eval/baseline.json)

Model replies are cached in eval/cache/chat.jsonl, like the Q&A evaluation (run_eval.py), so
a repeated run only pays for cases whose conversation changed. The legal text comes from Qdrant.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from run_eval import RESULTS_DIR, check_baseline, update_baseline  # same folder, same baseline file

from eu_ai_act_assistant import config
from eu_ai_act_assistant.agent import assess
from eu_ai_act_assistant.evaluation import aggregate_risk, score_risk_case
from eu_ai_act_assistant.guardrails import GuardrailError
from eu_ai_act_assistant.jsonl_cache import CHAT_PATH, JsonlCache

CASES_PATH = Path("eval/risk_cases.jsonl")


def run_case(case: dict, cache: JsonlCache) -> dict:
    row = {"id": case["id"], "language": case["language"], "expected_tiers": case["expected_tiers"]}
    start = time.perf_counter()
    try:
        a = assess(case["description"], cache=cache)
    except GuardrailError as error:
        # Blocked: no assessment. The scope check's few tokens are not counted (cost 0).
        return row | score_risk_case(case, [f"blocked:{error.reason}"], None, None, []) | {
            "cost_usd": 0.0, "latency_ms": round((time.perf_counter() - start) * 1000), "checks": {}}
    problems = [p for c in a.checks.values() for p in c.problems]
    latency = a.log["model_latency_ms"]  # cached model calls keep their original time
    return row | score_risk_case(case, a.possible_tiers, a.needs_human_review, a.transparency_obligations, problems) | {
        "cost_usd": a.log["cost_usd"], "latency_ms": latency, "review_reasons": a.review_reasons,
        "checks": {name: {"result": c.result, "provisions": c.provisions} for name, c in a.checks.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the risk-tier agent.")
    parser.add_argument("--offline", action="store_true", help="use only the cache; never call Bedrock")
    parser.add_argument("--model", help="chat model ID (default: CHAT_MODEL_ID)")
    parser.add_argument("--ids", help="only these case IDs, comma-separated")
    parser.add_argument("--check-baseline", action="store_true")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    if args.model:
        os.environ["CHAT_MODEL_ID"] = args.model
    config.get_settings.cache_clear()
    settings = config.get_settings()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    cases = [json.loads(line) for line in CASES_PATH.read_text(encoding="utf-8").splitlines()]
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids.split(","))]
    cache = JsonlCache(CHAT_PATH, allow_new=not args.offline)
    name = "risk-tier_" + settings.chat_model_id.split(".", 1)[-1].replace(":", "-")

    start, rows = time.perf_counter(), []
    for i, case in enumerate(cases, start=1):
        rows.append(run_case(case, cache))
        print(f"\r  {i}/{len(cases)} cases", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    metrics = aggregate_risk(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}_{name}.json"
    result = {"config": name, "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "chat_model_id": settings.chat_model_id, "metrics": metrics,
              "cache": {"hits": cache.hits, "misses": cache.misses},
              "run_seconds": round(time.perf_counter() - start), "rows": rows}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== {name} ===")
    for key, value in metrics.items():
        print(f"  {key:24} {value}")
    wrong = [r for r in rows if not r["tier_ok"] or r["review_ok"] is False or r["transparency_ok"] is False or r["quote_problem"]]
    if wrong:
        print("\n  Cases to look at:")
    for r in wrong:
        reasons = [f"tier {'/'.join(r['possible_tiers'])}, expected {'/'.join(r['expected_tiers'])}"] if not r["tier_ok"] else []
        reasons += ["review " + ("missing" if not r["review"] else "not expected")] if r["review_ok"] is False else []
        reasons += ["transparency wrong"] if r["transparency_ok"] is False else []
        reasons += [p for p in r["problems"] if p.startswith("quote")][:1]
        print(f"    {r['id']:8} {'; '.join(reasons)}")
    print(f"\n  cache: {result['cache']}, {result['run_seconds']} s\n  written: {out}")

    if args.ids and (args.check_baseline or args.update_baseline):
        sys.exit("The baseline is for all cases; run without --ids.")
    cases_hash = hashlib.sha256(CASES_PATH.read_bytes()).hexdigest()
    if args.update_baseline:
        update_baseline(name, metrics, cases_hash, out)
    if args.check_baseline:
        sys.exit(0 if check_baseline(name, metrics, cases_hash) else 1)


if __name__ == "__main__":
    main()
