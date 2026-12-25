"""Tests for the risk-tier agent with fake Bedrock and Qdrant clients (no network calls)."""

import json
import logging

import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock

from eu_ai_act_assistant.agent import CheckResult, assess, compute_tier, possible_tiers, review_reasons, validate_check
from eu_ai_act_assistant import agent
from eu_ai_act_assistant.llm import ChatResult
from eu_ai_act_assistant.retrieval import point_id


@pytest.fixture(autouse=True)
def scope_always_ok(monkeypatch):
    """The scope check is tested in test_guardrails.py; here it lets every description through,
    so the fake replies below are only those of the agent steps."""
    ok = ChatResult("YES", 0, 0, "qwen.qwen3-235b-a22b-2507-v1:0")
    monkeypatch.setattr(agent, "check_scope", lambda *args, **kwargs: ok)

FACTS = {"summary": "Screens job applications.", "purpose": "recruitment", "area": "employment",
         "role": "deployer", "affected_persons": "applicants", "uses_biometric_data": "no",
         "infers_emotions": "no", "profiles_natural_persons": "unknown", "interacts_with_natural_persons": "no",
         "generates_content": "no", "safety_component_of_product": "no", "missing_information": []}


def fake_qdrant() -> MagicMock:
    """Returns a short payload for every chunk ID except those containing '999'."""
    by_point = {}
    for lang in ("en", "de"):
        ids = ["art-5", "art-6", "art-50", "art-3-39", "annex-i-a", *(f"annex-iii-{n}" for n in range(1, 9))]
        for c in ids:
            number, _, part = c.removeprefix("art-").removeprefix("annex-").partition("-")
            doc_type = "annex" if c.startswith("annex") else "article"
            by_point[point_id(f"{lang}-{c}")] = SimpleNamespace(payload={
                "chunk_id": f"{lang}-{c}", "doc_type": doc_type, "number": number.upper() if doc_type == "annex" else number,
                "part": part.upper() if part.isalpha() else (part or None), "text": f"Text of {c}"})
    client = MagicMock()
    client.retrieve.side_effect = lambda collection, ids, with_payload: [by_point[i] for i in ids if i in by_point]
    return client


def turn(*tool_calls: tuple[str, dict], text: str | None = None) -> dict:
    content = [{"text": text}] if text else []
    content += [{"toolUse": {"toolUseId": f"t{i}", "name": n, "input": inp}} for i, (n, inp) in enumerate(tool_calls)]
    return {"output": {"message": {"role": "assistant", "content": content}},
            "stopReason": "tool_use" if tool_calls else "end_turn",
            "usage": {"inputTokens": 1000, "outputTokens": 100, "totalTokens": 1100}}


def check(result: str, provisions=()) -> tuple[str, dict]:
    return ("record_check", {"result": result, "provisions": list(provisions), "reasoning": "Because.",
                             "quotes": [], "missing_facts": []})


def fake_bedrock(*turns: dict) -> MagicMock:
    client = MagicMock()
    client.converse.side_effect = list(turns)
    return client


def test_high_risk_system_with_one_extra_legal_text():
    bedrock = fake_bedrock(
        turn(("record_facts", FACTS)),
        turn(check("does_not_apply", ["Article 5"])),
        turn(("get_legal_text", {"id": "annex-i-a"})),  # high-risk check loads Annex I section A
        turn(check("applies", ["Annex III point 4(a)"])),
        turn(check("does_not_apply", ["Article 50"])),
    )
    a = assess("An AI system that screens job applications for our HR team.", qdrant=fake_qdrant(), bedrock=bedrock)
    assert a.tier == "high_risk" and not a.transparency_obligations and not a.needs_human_review
    assert a.checks["high_risk"].chunks_read[-1] == "en-annex-i-a"
    assert a.checks["high_risk"].chunks_read[:2] == ["en-art-6", "en-annex-iii-1"]
    # the tool result went back to the model with the legal text
    sent = bedrock.converse.call_args_list[3].kwargs["messages"][2]["content"][0]["toolResult"]
    assert sent["toolUseId"] == "t0" and "Text of annex-i-a" in sent["content"][0]["text"]
    assert a.log["model_turns"] == 6 and a.log["input_tokens"] == 5000  # 5 agent turns + scope check
    assert a.note.startswith("Note:")


def test_order_of_checks_is_fixed_and_prompts_contain_the_articles():
    bedrock = fake_bedrock(turn(("record_facts", FACTS)), turn(check("does_not_apply")),
                           turn(check("does_not_apply")), turn(check("applies")))
    a = assess("Ein Chatbot für den Kundenservice unserer Bank.", qdrant=fake_qdrant(), bedrock=bedrock)
    prompts = [c.kwargs["messages"][0]["content"][0]["text"] for c in bedrock.converse.call_args_list[1:]]
    assert ["Text of art-5" in prompts[0], "Text of art-6" in prompts[1], "Text of art-50" in prompts[2]] == [True] * 3
    assert a.checks["prohibited"].chunks_read == ["de-art-5"]  # German description -> German text
    assert a.tier == "transparency" and a.note.startswith("Hinweis:")
    assert "German" in bedrock.converse.call_args_list[0].kwargs["system"][0]["text"]


def test_prohibited_skips_the_other_checks_and_needs_review():
    bedrock = fake_bedrock(turn(("record_facts", FACTS)), turn(check("applies", ["Article 5(1)(f)"])))
    a = assess("Emotion recognition of employees during work.", qdrant=fake_qdrant(), bedrock=bedrock)
    assert a.tier == "prohibited" and bedrock.converse.call_count == 2
    assert a.checks["high_risk"].result == a.checks["transparency"].result == "skipped"
    assert a.needs_human_review and "prohibited: always checked by a person" in a.review_reasons


def test_text_not_allowed_in_the_check_is_refused():
    bedrock = fake_bedrock(turn(("record_facts", FACTS)), turn(("get_legal_text", {"id": "art-99"})),
                           turn(("get_legal_text", {"id": "art-3-999"})),
                           turn(check("does_not_apply")), turn(check("does_not_apply")), turn(check("does_not_apply")))
    a = assess("A spam filter.", qdrant=fake_qdrant(), bedrock=bedrock)
    # messages of the Article 5 check: prompt, call, result, call, result, ... (the list keeps growing,
    # so we index by position instead of taking the last message of a call)
    messages = bedrock.converse.call_args_list[3].kwargs["messages"]
    first, second = messages[2]["content"][0]["toolResult"], messages[4]["content"][0]["toolResult"]
    assert first["status"] == "error" and "Not available" in first["content"][0]["text"]
    assert second["status"] == "error" and "Unknown ID" in second["content"][0]["text"]
    assert a.checks["prohibited"].chunks_read == ["en-art-5"] and a.tier == "minimal"


def test_last_round_forces_record_check():
    loads = [turn(("get_legal_text", {"id": "art-3-39"})) for _ in range(3)]
    bedrock = fake_bedrock(turn(("record_facts", FACTS)), *loads, turn(check("does_not_apply")),
                           turn(check("does_not_apply")), turn(check("does_not_apply")))
    assess("A spam filter.", qdrant=fake_qdrant(), bedrock=bedrock)
    forced = [c.kwargs["toolConfig"].get("toolChoice") for c in bedrock.converse.call_args_list[1:5]]
    assert forced == [None, None, None, {"tool": {"name": "record_check"}}]


def test_text_reply_is_answered_with_a_reminder_and_unclear_needs_review(caplog):
    facts = FACTS | {"missing_information": ["who uses the outputs"]}
    bedrock = fake_bedrock(turn(("record_facts", facts)), turn(text="I think it is fine."),
                           turn(check("does_not_apply")), turn(check("unclear")), turn(check("does_not_apply")))
    with caplog.at_level(logging.INFO, logger="eu_ai_act_assistant.requests"):
        a = assess("A tool that ranks students.", qdrant=fake_qdrant(), bedrock=bedrock)
    reminder = bedrock.converse.call_args_list[2].kwargs["messages"][2]["content"][0]["text"]
    assert "record_check" in reminder
    assert a.tier == "unclear" and a.possible_tiers == ["high_risk", "minimal"] and a.needs_human_review
    assert a.review_reasons == ["high_risk: unclear"]  # missing facts alone are no reason for review
    log = json.loads(caplog.records[-1].getMessage())
    assert log["check_results"]["high_risk"] == "unclear" and "ranks students" not in caplog.text


def test_compute_tier_order():
    c = lambda p, h, t: {"prohibited": CheckResult("prohibited", p), "high_risk": CheckResult("high_risk", h),
                         "transparency": CheckResult("transparency", t)}
    assert compute_tier(c("does_not_apply", "applies", "applies")) == "high_risk"
    assert compute_tier(c("does_not_apply", "does_not_apply", "does_not_apply")) == "minimal"
    # an unclear check never lowers the tier: it makes the tier "unclear" with the possibilities
    assert compute_tier(c("does_not_apply", "unclear", "applies")) == "unclear"
    assert possible_tiers(c("does_not_apply", "unclear", "applies")) == ["high_risk", "transparency"]
    assert possible_tiers(c("unclear", "applies", "does_not_apply")) == ["prohibited", "high_risk"]
    assert possible_tiers(c("does_not_apply", "unclear", "does_not_apply")) == ["high_risk", "minimal"]
    assert possible_tiers(c("unclear", "unclear", "unclear")) == ["prohibited", "high_risk", "transparency", "minimal"]


ART_5_TEXT = ("Article 5 – Prohibited AI practices\n1. The following AI practices shall be prohibited:\n"
              "(f) the use of AI systems to infer emotions of a natural person in the areas of workplace and "
              "education institutions, except where ... for medical or safety reasons;")


def result(**kwargs) -> CheckResult:
    return CheckResult("prohibited", **({"result": "applies", "provisions": ["Article 5(1)(f)"],
                                         "chunks_read": ["en-art-5"]} | kwargs))


def test_valid_result_has_no_problems():
    r = validate_check(result(quotes=["infer emotions of a natural person in the areas of workplace",
                                      "to infer   emotions ... for medical or safety reasons"]), [ART_5_TEXT])
    assert r.problems == [] and r.result == "applies"


def test_invented_quote_and_unread_article_are_problems():
    r = validate_check(result(provisions=["Article 5(1)(f)", "Article 99(3)"],
                              quotes=["emotion recognition is always prohibited"]), [ART_5_TEXT])
    assert r.problems == ["cites art-99, which was not in the legal text read",
                          "quote not found in the legal text: 'emotion recognition is always prohibited'"]


def test_cross_reference_in_the_text_read_counts_as_grounded():
    text = "Article 6 – ...\n4. Such provider shall be subject to the registration obligation set out in Article 49(2)."
    r = validate_check(CheckResult("high_risk", "applies", ["Article 6(4)", "Article 49(2)"],
                                   chunks_read=["en-art-6"]), [text])
    assert r.problems == []


def test_invalid_result_becomes_unclear_and_applies_needs_a_provision():
    assert validate_check(result(result="maybe"), [ART_5_TEXT]).result == "unclear"
    assert validate_check(result(provisions=[]), [ART_5_TEXT]).problems == ["result 'applies' without a cited provision"]


def test_review_reasons():
    ok = lambda name: CheckResult(name, "does_not_apply")
    checks = {"prohibited": ok("prohibited"), "high_risk": ok("high_risk"), "transparency": ok("transparency")}
    assert review_reasons(checks) == []
    checks["high_risk"] = CheckResult("high_risk", "unclear", missing_facts=["who is affected"], problems=["x"])
    assert review_reasons(checks) == ["high_risk: unclear (missing: who is affected)", "high_risk: x"]


def test_german_quotation_marks_do_not_matter():
    text = "39. „Emotionserkennungssystem“ ein KI-System, das dem Zweck dient, Emotionen abzuleiten;"
    r = validate_check(CheckResult("transparency", "applies", ["Artikel 3 Nummer 39"], chunks_read=["de-art-3-39"],
                                   quotes=['"Emotionserkennungssystem" ein KI-System, das dem Zweck dient']), [text])
    assert r.problems == []


def test_label_before_a_quote_is_ignored_but_a_summary_is_not_a_quote():
    ok = validate_check(result(quotes=["Article 5(1)(f): 'infer emotions of a natural person in the areas of workplace'",
                                       "Artikel 5 Absatz 1 – infer emotions of a natural person"]), [ART_5_TEXT])
    assert ok.problems == []
    summary = validate_check(result(quotes=["Article 5 lists prohibited practices such as emotion recognition"]), [ART_5_TEXT])
    assert len(summary.problems) == 1


def test_slightly_reworded_quote_passes_but_not_half_of_one():
    text = ("(f) the placing on the market, the putting into service for this specific purpose, or the use of "
            "AI systems to infer emotions of a natural person in the areas of workplace and education institutions")
    reworded = "or the use of AI systems to infer emotions of a natural person in the areas of the workplace"  # 90 % exact
    half = "the use of AI systems to infer emotions of employees and customers in all shops and offices of a company"
    assert validate_check(result(quotes=[reworded]), [text]).problems == []
    assert len(validate_check(result(quotes=[half]), [text]).problems) == 1


def test_quote_with_a_few_words_changed_in_the_middle_passes():
    text = ("(bb) the placing on the market, the putting into service or the use of an AI system that generates or "
            "manipulates material or performance within the meaning of Article 2, points (c) and (e), of Directive "
            "2011/93/EU, except where a 'without right' defence applies under national law;")
    edited = ("the placing on the market, the putting into service or the use of AI systems that generate or manipulate "
              "material or performance within the meaning of Article 2, points (c) and (e), of Directive 2011/93/EU")
    assert validate_check(result(quotes=[edited]), [text]).problems == []


def test_exception_needs_review():
    ok = lambda name: CheckResult(name, "does_not_apply")
    checks = {"prohibited": CheckResult("prohibited", "does_not_apply", relies_on_exception=True),
              "high_risk": ok("high_risk"), "transparency": ok("transparency")}
    assert review_reasons(checks) == ["prohibited: the result depends on an exception"]
