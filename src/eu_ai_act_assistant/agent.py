"""Risk-tier agent: which risk tier of the EU AI Act an AI system probably falls into.

CLI:  uv run python -m eu_ai_act_assistant.agent "An app that screens job applications ..."

Steps (always in this order; the code decides the order, not the model):
1. facts        the model extracts the facts from the description (tool record_facts)
2. prohibited   Article 5 -> does a prohibited practice apply?
3. high_risk    Article 6 with Annex III (Annex I sections on request) -> high-risk?
4. transparency Article 50 -> transparency obligations?
5. tier         computed by code from the three results, not by the model: if a check is
                "unclear", the tier is "unclear" and possible_tiers lists what it could be

The code also checks each result (validate_check): every cited provision must come from text the
model was given, every quote must occur in that text word for word, and the result must be one
of the allowed values. A problem, an "unclear" result or a prohibited practice -> human review.

Each check gets the legal text it needs by fixed chunk ID, not by search, so a missed search
result can never hide a prohibition. In a check the model may load more text with the tool
get_legal_text (definitions of Article 3, Annex I sections) and ends with record_check.
"""

import argparse
import difflib
import json
import logging
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field

from eu_ai_act_assistant.answer import citation_label, ms_since
from eu_ai_act_assistant.config import estimate_cost, get_settings
from eu_ai_act_assistant.evaluation import cited_documents, document_of
from eu_ai_act_assistant.guardrails import GuardrailError, check_input, check_scope, log_blocked
from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.llm import ToolTurn, converse_with_tools, tool, tool_result
from eu_ai_act_assistant.retrieval import get_qdrant_client, point_id
from eu_ai_act_assistant.translate import LANGUAGE_NAMES

logger = logging.getLogger("eu_ai_act_assistant.requests")

LEGAL_NOTE = {"en": "Note: This is an automated first assessment, not legal advice.",
              "de": "Hinweis: Dies ist eine automatische Ersteinschätzung, keine Rechtsberatung."}
MAX_ROUNDS_PER_CHECK = 4  # model turns per check before record_check is forced
YES_NO = {"type": "string", "enum": ["yes", "no", "unknown"]}


@dataclass(frozen=True)
class Check:
    name: str
    question: str  # what the model must decide
    preloaded: tuple[str, ...]  # chunk IDs without language, put into the prompt
    allowed: str  # regex of the chunk IDs the model may load with get_legal_text


CHECKS = (
    Check("prohibited", "Is the AI system, or its described use, a prohibited AI practice under Article 5?",
          ("art-5",), r"art-3-\d+[a-z]?"),
    Check("high_risk", "Is the AI system high-risk under Article 6, either (1) as a safety component of a "
          "product, or a product, covered by Annex I, or (2) because it is listed in Annex III? Consider the "
          "exceptions in Article 6(3), and that profiling of natural persons is always high-risk.",
          ("art-6", *(f"annex-iii-{n}" for n in range(1, 9))), r"art-3-\d+[a-z]?|annex-i-[ab]"),
    Check("transparency", "Does Article 50 impose transparency obligations on the provider or deployer of "
          "the AI system?", ("art-50",), r"art-3-\d+[a-z]?"),
)

SYSTEM_PROMPT = """You assess AI systems under the EU AI Act: Regulation (EU) 2024/1689 as amended \
by Regulation (EU) 2026/1744, consolidated version of 27 July 2026.

Rules:
1. Use only the legal text given in this conversation (in <legal_text> or from get_legal_text). \
Never cite an article, annex or point you have not been given.
2. Decide from the facts in the description. Do not assume facts that are not there. Use "unclear" \
only if a missing fact could really change the result, and name that fact; if the described system \
plainly has nothing to do with a provision, decide without asking for more facts.
3. Cite precise provisions, e.g. "Article 5(1)(f)" or "Annex III point 4(a)".
4. Write all free text (reasoning, facts, missing facts) in {language}."""

FACTS_TOOL = tool(
    "record_facts",
    "Record the facts of the AI system as stated in the description. Use 'unknown' when the "
    "description does not say.",
    {
        "summary": {"type": "string", "description": "one sentence: what the system does"},
        "purpose": {"type": "string", "description": "intended purpose"},
        "area": {"type": "string", "description": "area of use, e.g. employment, education, law enforcement"},
        "role": {"type": "string", "enum": ["provider", "deployer", "both", "unknown"],
                 "description": "role of the person asking: develops/sells it (provider) or uses it (deployer)"},
        "affected_persons": {"type": "string", "description": "who is affected by the outputs"},
        "uses_biometric_data": YES_NO,
        "infers_emotions": YES_NO,
        "profiles_natural_persons": YES_NO,
        "interacts_with_natural_persons": YES_NO,
        "generates_content": {**YES_NO, "description": "generates or manipulates text, image, audio or video"},
        "safety_component_of_product": {**YES_NO, "description": "safety component of a product, or itself a product"},
        "missing_information": {"type": "array", "items": {"type": "string"},
                                "description": "only facts that could change the risk tier and that the "
                                               "description does not give, as short questions; do not list "
                                               "a field just because it is 'unknown'; empty if none"},
    },
    ["summary", "purpose", "area", "role", "affected_persons", "uses_biometric_data", "infers_emotions",
     "profiles_natural_persons", "interacts_with_natural_persons", "generates_content",
     "safety_component_of_product", "missing_information"],
)

GET_LEGAL_TEXT_TOOL = tool(
    "get_legal_text",
    "Load more legal text by ID: a definition of Article 3 ('art-3-4' for point (4)) or, in the "
    "high-risk check, a section of Annex I ('annex-i-a', 'annex-i-b').",
    {"id": {"type": "string", "description": "chunk ID, e.g. art-3-39"}},
    ["id"],
)

CHECK_TOOL = tool(
    "record_check",
    "Record the result of this check. Call it exactly once, at the end.",
    {
        "result": {"type": "string", "enum": ["applies", "does_not_apply", "unclear"]},
        "provisions": {"type": "array", "items": {"type": "string"},
                       "description": "provisions the result is based on, e.g. 'Article 5(1)(f)'"},
        "reasoning": {"type": "string", "description": "2-4 sentences"},
        "quotes": {"type": "array", "items": {"type": "string"},
                   "description": "short passages copied word for word from the legal text that support the "
                                  "result: only the words of the law, without a label such as 'Article 5(1)(f):'; "
                                  "mark left-out words with '...'"},
        "missing_facts": {"type": "array", "items": {"type": "string"},
                          "description": "facts that would change or settle the result"},
        "relies_on_exception": {"type": "boolean",
                                "description": "true if the result depends on an exception or derogation, e.g. "
                                               "medical or safety reasons in Article 5(1)(f), or Article 6(3)"},
    },
    ["result", "provisions", "reasoning", "quotes", "missing_facts", "relies_on_exception"],
)


@dataclass
class CheckResult:
    name: str
    result: str  # "applies", "does_not_apply", "unclear" or "skipped"
    provisions: list[str] = field(default_factory=list)
    reasoning: str = ""
    quotes: list[str] = field(default_factory=list)
    missing_facts: list[str] = field(default_factory=list)
    chunks_read: list[str] = field(default_factory=list)  # chunk IDs the model was given
    problems: list[str] = field(default_factory=list)  # found by validate_check
    relies_on_exception: bool = False  # an exception is a legal judgement -> human review


@dataclass
class Assessment:
    tier: str  # "prohibited", "high_risk", "transparency", "minimal", or "unclear" (see possible_tiers)
    possible_tiers: list[str]  # one tier, or several if a check was unclear (highest first)
    transparency_obligations: bool  # can come on top of "high_risk"
    needs_human_review: bool
    review_reasons: list[str]
    facts: dict
    checks: dict[str, CheckResult]
    request_id: str
    note: str  # "not legal advice", in the language of the description
    log: dict


class Usage:
    """Tokens, cost and model turns of all model calls of one assessment."""

    def __init__(self) -> None:
        self.input_tokens = self.output_tokens = self.turns = 0
        self.model_ms = 0  # time of the model calls; a cached call counts with its original time
        self.cost: float | None = 0.0

    def add(self, turn: ToolTurn) -> None:  # also takes a ChatResult (scope check): same fields
        self.input_tokens += turn.input_tokens
        self.output_tokens += turn.output_tokens
        self.turns += 1
        self.model_ms += turn.latency_ms
        cost = estimate_cost(turn.model_id, turn.input_tokens, turn.output_tokens)
        self.cost = None if cost is None or self.cost is None else self.cost + cost


def load_chunks(chunk_ids: list[str], qdrant=None) -> dict[str, dict]:
    """Payloads of these chunks by ID (with language), straight from Qdrant; unknown IDs are left out."""
    qdrant = qdrant or get_qdrant_client()
    records = qdrant.retrieve(get_settings().qdrant_collection, ids=[point_id(c) for c in chunk_ids], with_payload=True)
    found = {r.payload["chunk_id"]: r.payload for r in records}
    return {c: found[c] for c in chunk_ids if c in found}  # keep the order of chunk_ids


def legal_text(payload: dict) -> str:
    return f'<legal_text label="{citation_label(payload)}">\n{payload["text"]}\n</legal_text>'


def system_prompt(language: str) -> str:
    return SYSTEM_PROMPT.format(language=LANGUAGE_NAMES[language])


def user_message(text: str) -> dict:
    return {"role": "user", "content": [{"text": text}]}


def extract_facts(description: str, language: str, usage: Usage, bedrock=None, cache=None) -> dict:
    messages = [user_message(f"<description>\n{description}\n</description>\n\n"
                             "Record the facts of this AI system with record_facts.")]
    turn = converse_with_tools(system_prompt(language), messages, [FACTS_TOOL], force_tool="record_facts",
                               client=bedrock, cache=cache)
    usage.add(turn)
    return turn.tool_calls[0].input


def run_check(check: Check, description: str, facts: dict, language: str, usage: Usage,
              qdrant=None, bedrock=None, cache=None) -> CheckResult:
    """One check as a small loop: the model may load legal text and ends with record_check."""
    preloaded = load_chunks([f"{language}-{c}" for c in check.preloaded], qdrant)
    chunks_read = list(preloaded)
    texts = [p["text"] for p in preloaded.values()]  # everything the model read, for validate_check
    prompt = ("\n\n".join(legal_text(p) for p in preloaded.values())
              + f"\n\n<description>\n{description}\n</description>\n\n"
              + f"<facts>\n{json.dumps(facts, ensure_ascii=False, indent=1)}\n</facts>\n\n"
              + f"Question: {check.question}\nEnd with record_check.")
    messages = [user_message(prompt)]
    system, tools = system_prompt(language), [GET_LEGAL_TEXT_TOOL, CHECK_TOOL]

    for round_number in range(1, MAX_ROUNDS_PER_CHECK + 1):
        force = "record_check" if round_number == MAX_ROUNDS_PER_CHECK else None
        turn = converse_with_tools(system, messages, tools, force_tool=force, client=bedrock, cache=cache)
        usage.add(turn)
        record = next((c for c in turn.tool_calls if c.name == "record_check"), None)
        if record is not None:
            return validate_check(check_result(check.name, record.input, chunks_read), texts)
        if not turn.tool_calls:  # plain text instead of a tool call: ask for the result
            messages += [turn.message, user_message("Record your result with record_check.")]
            continue
        results = []
        for call in turn.tool_calls:  # get_legal_text (the only other tool)
            chunk = call.input.get("id", "")
            if not re.fullmatch(check.allowed, chunk):
                results.append(tool_result(call, f"Not available in this check: {chunk!r}", error=True))
            elif not (found := load_chunks([f"{language}-{chunk}"], qdrant)):
                results.append(tool_result(call, f"Unknown ID: {chunk!r}", error=True))
            else:
                chunks_read += list(found)
                texts += [p["text"] for p in found.values()]
                results.append(tool_result(call, legal_text(next(iter(found.values())))))
        messages += [turn.message, {"role": "user", "content": results}]
    raise RuntimeError("unreachable: the last round forces record_check")


def check_result(name: str, data: dict, chunks_read: list[str]) -> CheckResult:
    """CheckResult from the record_check input. Read field by field, so a missing or extra
    field from the model does not crash the request (step 3 checks the content)."""
    as_list = lambda value: value if isinstance(value, list) else []
    return CheckResult(name, str(data.get("result", "unclear")), as_list(data.get("provisions")),
                       str(data.get("reasoning", "")), as_list(data.get("quotes")),
                       as_list(data.get("missing_facts")), chunks_read,
                       relies_on_exception=data.get("relies_on_exception") is True)


RESULTS = ("applies", "does_not_apply", "unclear")
# A label the model puts before a quote, e.g. "Article 50(1): " or "Anhang III Nummer 4 –".
QUOTE_MATCH = 0.8  # a quote counts if 80 % of its characters match the closest place in the text
QUOTE_LABEL = re.compile(r"^(article|artikel|art\.|annex|anhang)\s+[\w().]+(\s+(nummer|point|punkt|absatz)\s+[\w().]+)?\s*[:–-]?\s*")


def _squash(text: str) -> str:
    """Lower case, one space between words, plain hyphens, no quotation marks: so a quote still
    matches when the model changed only line breaks or typography (German „…“ written as "…")."""
    text = text.lower().replace("\u2011", "-")
    text = re.sub(r"[\"„“”‚‘’'«»]", "", text)
    return " ".join(text.split())


def quote_found(piece: str, text: str) -> bool:
    """True if the piece occurs in the text, or nearly: the longest exact match shows where in the
    text the quote comes from, and at least QUOTE_MATCH of the quote's characters must match that
    place. So a quote with a few words left out or changed ("an AI system" for "AI systems")
    passes; a summary or invented text has no such place and fails."""
    if piece in text:
        return True
    longest = difflib.SequenceMatcher(None, piece, text, autojunk=False).find_longest_match(0, len(piece), 0, len(text))
    start = max(0, longest.b - longest.a - 20)
    place = text[start: longest.b - longest.a + len(piece) + 20]
    matched = sum(block.size for block in difflib.SequenceMatcher(None, piece, place, autojunk=False).get_matching_blocks())
    return matched >= QUOTE_MATCH * len(piece)


def validate_check(result: CheckResult, texts: list[str]) -> CheckResult:
    """Code checks of one result. Problems are added to result.problems; an invalid result
    becomes "unclear", so the tier never rests on it."""
    if result.result not in RESULTS:
        result.problems.append(f"invalid result {result.result!r}")
        result.result = "unclear"
    if result.result == "applies" and not result.provisions:
        result.problems.append("result 'applies' without a cited provision")
    # Cited documents must be among the texts read, or be cross-referenced in them
    # (Article 6(4) refers to Article 49(2), so citing Article 49 there is grounded).
    read = {document_of(c.split("-", 1)[1]) for c in result.chunks_read}
    read |= {doc for text in texts for doc in cited_documents(text)}
    cited = cited_documents(" ".join(result.provisions) + " " + result.reasoning)
    for doc in sorted(cited - read):
        result.problems.append(f"cites {doc}, which was not in the legal text read")
    # A quote may skip words with "..."; each piece must occur in the text read.
    all_text = _squash(" ".join(texts))
    for quote in result.quotes:
        pieces = [p.strip() for p in re.split(r"\.\.\.|…", QUOTE_LABEL.sub("", _squash(quote)))]
        if not all(quote_found(p, all_text) for p in pieces if p):
            result.problems.append(f"quote not found in the legal text: {quote[:80]!r}")
    return result


TIER_OF_CHECK = {"prohibited": "prohibited", "high_risk": "high_risk", "transparency": "transparency"}


def possible_tiers(checks: dict[str, CheckResult]) -> list[str]:
    """The tiers the system could fall into, highest first. Checks go from the highest tier down:
    "applies" settles the tier (lower ones no longer matter), "unclear" adds its tier as a
    possibility and goes on. If nothing applies, "minimal" is the last possibility.
    Example: Art. 5 unclear, Art. 6 applies -> ["prohibited", "high_risk"]."""
    tiers = []
    for name, tier in TIER_OF_CHECK.items():
        if checks[name].result == "applies":
            return tiers + [tier]
        if checks[name].result == "unclear":
            tiers.append(tier)
    return tiers + ["minimal"]


def compute_tier(checks: dict[str, CheckResult]) -> str:
    """The one tier if it is settled, else "unclear" (never a guess that could be too low)."""
    tiers = possible_tiers(checks)
    return tiers[0] if len(tiers) == 1 else "unclear"


def review_reasons(checks: dict[str, CheckResult]) -> list[str]:
    """Why a person should look at the assessment; empty if not needed. Missing facts count
    only where they leave a check unclear (the model lists many facts that change nothing)."""
    reasons = []
    for c in checks.values():
        if c.result == "unclear":
            reasons.append(f"{c.name}: unclear" + (f" (missing: {'; '.join(c.missing_facts)})" if c.missing_facts else ""))
        reasons += [f"{c.name}: {problem}" for problem in c.problems]
        if c.relies_on_exception:
            reasons.append(f"{c.name}: the result depends on an exception")
    if checks["prohibited"].result == "applies":
        reasons.append("prohibited: always checked by a person")
    return reasons


def assess(description: str, qdrant=None, bedrock=None, cache: JsonlCache | None = None) -> Assessment:
    """Raises GuardrailError if the description is blocked (too long, injection, not an AI system)."""
    settings = get_settings()
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    usage, latency = Usage(), {}
    try:
        guarded = check_input(description)
        usage.add(check_scope(guarded.text, guarded.language, client=bedrock, cache=cache))
    except GuardrailError as error:
        log_blocked("risk-tier", request_id, error, ms_since(start))
        raise
    latency["guardrails"] = ms_since(start)
    description, language = guarded.text, guarded.language  # PII masked from here on

    t = time.perf_counter()
    facts = extract_facts(description, language, usage, bedrock, cache)
    latency["facts"] = ms_since(t)
    checks: dict[str, CheckResult] = {}
    for check in CHECKS:
        if checks.get("prohibited") and checks["prohibited"].result == "applies":
            checks[check.name] = CheckResult(check.name, "skipped")  # a prohibited system may not be used at all
            continue
        t = time.perf_counter()
        checks[check.name] = run_check(check, description, facts, language, usage, qdrant, bedrock, cache)
        latency[check.name] = ms_since(t)
    latency["total"] = ms_since(start)

    tier, tiers = compute_tier(checks), possible_tiers(checks)
    reasons = review_reasons(checks)
    # One JSON line per request, like answer.py. No description or facts: they may contain personal data.
    record = {
        "request_id": request_id,
        "endpoint": "risk-tier",
        "latency_ms": latency,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "model_turns": usage.turns,
        "model_latency_ms": usage.model_ms,  # sum of all model calls (realistic also when cached)
        "cost_usd": None if usage.cost is None else round(usage.cost, 6),
        "chat_model_id": settings.chat_model_id,
        "chunks_used": sum(len(c.chunks_read) for c in checks.values()),
        "tier": tier,
        "possible_tiers": tiers,
        "check_results": {name: c.result for name, c in checks.items()},
        "needs_human_review": bool(reasons),
        "validation_problems": sum(len(c.problems) for c in checks.values()),
        "pii_masked": guarded.pii_masked,
    }
    logger.info(json.dumps(record))
    return Assessment(tier, tiers, checks["transparency"].result == "applies", bool(reasons), reasons, facts,
                      checks, request_id, LEGAL_NOTE[language], record)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the EU AI Act risk tier of an AI system.")
    parser.add_argument("description", help="what the AI system does, who uses it and on whom")
    parser.add_argument("--json", action="store_true", help="print the whole assessment as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        a = assess(args.description)
    except GuardrailError as error:
        sys.exit(error.message)
    if args.json:
        print(json.dumps({k: v for k, v in asdict(a).items() if k != "log"}, ensure_ascii=False, indent=2))
        return
    tier = a.tier if a.tier != "unclear" else f"unclear, possibly {' or '.join(a.possible_tiers)}"
    print(f"Tier: {tier}" + (" + transparency obligations (Article 50)" if "high_risk" in a.possible_tiers and a.transparency_obligations else ""))
    for c in a.checks.values():
        print(f"\n[{c.name}] {c.result}  {', '.join(c.provisions)}\n  {c.reasoning}")
        for missing in c.missing_facts:
            print(f"  missing: {missing}")
        for problem in c.problems:
            print(f"  PROBLEM: {problem}")
    if a.facts.get("missing_information"):
        print("\nOpen questions:\n  " + "\n  ".join(a.facts["missing_information"]))
    if a.needs_human_review:
        print("\nNeeds human review:\n  " + "\n  ".join(a.review_reasons))
    print(f"\n{a.note}")


if __name__ == "__main__":
    main()
