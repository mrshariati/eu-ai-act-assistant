"""Tests for tool use (llm.converse_with_tools) with a fake Bedrock client."""

from unittest.mock import MagicMock

from eu_ai_act_assistant.jsonl_cache import JsonlCache
from eu_ai_act_assistant.llm import ToolCall, converse_with_tools, tool, tool_result

GET_ARTICLE = tool("get_article", "Text of one article.", {"number": {"type": "string"}}, ["number"])
QUESTION = [{"role": "user", "content": [{"text": "Is emotion recognition at work prohibited?"}]}]


def fake_bedrock(content: list[dict], stop_reason: str = "tool_use") -> MagicMock:
    client = MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 300, "outputTokens": 20, "totalTokens": 320},
    }
    return client


def test_tool_call_is_read_from_the_reply():
    reply = [{"reasoningContent": {"reasoningText": {"text": "I should read Article 5."}}},
             {"toolUse": {"toolUseId": "t1", "name": "get_article", "input": {"number": "5"}}}]
    turn = converse_with_tools("system", QUESTION, [GET_ARTICLE], client=fake_bedrock(reply))
    assert turn.stop_reason == "tool_use" and turn.text == ""
    assert turn.tool_calls == [ToolCall("t1", "get_article", {"number": "5"})]
    assert turn.message["content"] == reply  # reasoning stays, it must go back unchanged
    assert (turn.input_tokens, turn.output_tokens) == (300, 20)


def test_final_text_answer():
    turn = converse_with_tools("system", QUESTION, [GET_ARTICLE],
                               client=fake_bedrock([{"text": " Yes, Article 5(1)(f). "}], "end_turn"))
    assert turn.tool_calls == [] and turn.text == "Yes, Article 5(1)(f)."


def test_force_tool_sets_tool_choice():
    client = fake_bedrock([{"toolUse": {"toolUseId": "t1", "name": "get_article", "input": {"number": "5"}}}])
    converse_with_tools("system", QUESTION, [GET_ARTICLE], force_tool="get_article", client=client)
    config = client.converse.call_args.kwargs["toolConfig"]
    assert config == {"tools": [GET_ARTICLE], "toolChoice": {"tool": {"name": "get_article"}}}


def test_tool_result_blocks():
    call = ToolCall("t1", "get_article", {"number": "999"})
    assert tool_result(call, {"text": "..."}) == {"toolResult": {"toolUseId": "t1", "content": [{"json": {"text": "..."}}]}}
    error = tool_result(call, "Unknown article 999", error=True)["toolResult"]
    assert error["status"] == "error" and error["content"] == [{"text": "Unknown article 999"}]


def test_cache_returns_the_same_turn_without_a_second_call(tmp_path):
    cache = JsonlCache(tmp_path / "chat.jsonl")
    client = fake_bedrock([{"toolUse": {"toolUseId": "t1", "name": "get_article", "input": {"number": "5"}}}])
    first = converse_with_tools("system", QUESTION, [GET_ARTICLE], client=client, cache=cache)
    again = converse_with_tools("system", QUESTION, [GET_ARTICLE], client=client,
                                cache=JsonlCache(tmp_path / "chat.jsonl"))  # read back from the file
    assert client.converse.call_count == 1
    assert again.cached and again.tool_calls == first.tool_calls and again.input_tokens == 300
