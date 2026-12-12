"""Call a chat model through the Bedrock Converse API.

Converse works the same way for all Bedrock chat models, so CHAT_MODEL_ID can change
without code changes. Some models (gpt-oss, DeepSeek) return a reasoning block before
the answer, so we take the first block that has "text". converse_with_tools (below) adds
tool use for the risk-tier agent.

With a cache (evaluation runs), a call with exactly the same model, limits and prompts is
read from eval/cache/chat.jsonl instead of calling Bedrock. The cached result keeps the
original tokens and latency, so cost and latency reports stay realistic.
"""

import json
import time
from dataclasses import dataclass

from eu_ai_act_assistant.config import get_bedrock_client, get_settings
from eu_ai_act_assistant.jsonl_cache import JsonlCache, make_key

TEMPERATURE = 0  # the same question gives (almost) the same answer, which helps evaluation


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    latency_ms: int = 0  # time of the Bedrock call (the original call if cached)
    cached: bool = False


def chat(
    system: str,
    user: str,
    model_id: str | None = None,
    max_tokens: int = 1024,
    client=None,
    cache: JsonlCache | None = None,
) -> ChatResult:
    model_id = model_id or get_settings().chat_model_id
    key = make_key(model_id, str(max_tokens), str(TEMPERATURE), system, user)
    if cache is not None and (record := cache.get(key, user[-200:])) is not None:
        return ChatResult(record["text"], record["input_tokens"], record["output_tokens"],
                          model_id, record["latency_ms"], cached=True)

    client = client or get_bedrock_client()
    start = time.perf_counter()
    response = client.converse(
        modelId=model_id,
        system=[{"text": system}],
        messages=[{"role": "user", "content": [{"text": user}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": TEMPERATURE},
    )
    latency_ms = round((time.perf_counter() - start) * 1000)
    content = response["output"]["message"]["content"]
    text = next((block["text"] for block in content if "text" in block), "")
    usage = response["usage"]
    result = ChatResult(text.strip(), usage["inputTokens"], usage["outputTokens"], model_id, latency_ms)
    if cache is not None:
        # The prompts are not stored (they contain whole chunks); the key identifies them.
        cache.put(key, {"model_id": model_id, "text": result.text, "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens, "latency_ms": latency_ms})
    return result


# --- Tool use (risk-tier agent) -------------------------------------------------------------


@dataclass
class ToolCall:
    id: str  # toolUseId: the result we send back must carry the same ID
    name: str
    input: dict


@dataclass
class ToolTurn:
    """One reply of the model in a conversation with tools."""
    message: dict  # the whole assistant message; append it unchanged to the conversation
    stop_reason: str  # "tool_use" (wants tool results), "end_turn", "max_tokens", ...
    tool_calls: list[ToolCall]
    text: str  # first text block, "" if none (the model may only call tools)
    input_tokens: int
    output_tokens: int
    model_id: str
    latency_ms: int = 0
    cached: bool = False


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """A tool definition in the format of the Converse API (JSON Schema for the input)."""
    schema = {"type": "object", "properties": properties, "required": required}
    return {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": schema}}}


def tool_result(call: ToolCall, result: dict | str, error: bool = False) -> dict:
    """A content block that answers one tool call. Several go into one "user" message."""
    content = [{"text": result} if isinstance(result, str) else {"json": result}]
    block = {"toolUseId": call.id, "content": content}
    if error:
        block["status"] = "error"  # tells the model that the call failed, e.g. an unknown article
    return {"toolResult": block}


def converse_with_tools(
    system: str,
    messages: list[dict],
    tools: list[dict],
    force_tool: str | None = None,
    model_id: str | None = None,
    max_tokens: int = 2048,
    client=None,
    cache: JsonlCache | None = None,
) -> ToolTurn:
    """One model turn with tools. The caller runs the tools and calls this again with the
    results (see agent.py). force_tool makes the model call exactly that tool, which we use to
    get the final result as structured data instead of free text.

    Reasoning blocks (gpt-oss) stay in `message`; they must go back to the model unchanged."""
    model_id = model_id or get_settings().chat_model_id
    tool_config: dict = {"tools": tools}
    if force_tool:
        tool_config["toolChoice"] = {"tool": {"name": force_tool}}
    key = make_key(model_id, str(max_tokens), str(TEMPERATURE), system,
                   json.dumps(messages, sort_keys=True, ensure_ascii=False),
                   json.dumps(tool_config, sort_keys=True, ensure_ascii=False))
    if cache is not None and (record := cache.get(key, json.dumps(messages[-1], ensure_ascii=False)[-200:])) is not None:
        return _tool_turn(record["message"], record["stop_reason"], record["input_tokens"],
                          record["output_tokens"], model_id, record["latency_ms"], cached=True)

    client = client or get_bedrock_client()
    start = time.perf_counter()
    response = client.converse(
        modelId=model_id,
        system=[{"text": system}],
        messages=messages,
        toolConfig=tool_config,
        inferenceConfig={"maxTokens": max_tokens, "temperature": TEMPERATURE},
    )
    latency_ms = round((time.perf_counter() - start) * 1000)
    message, usage = response["output"]["message"], response["usage"]
    if cache is not None:
        cache.put(key, {"model_id": model_id, "message": message, "stop_reason": response["stopReason"],
                        "input_tokens": usage["inputTokens"], "output_tokens": usage["outputTokens"],
                        "latency_ms": latency_ms})
    return _tool_turn(message, response["stopReason"], usage["inputTokens"], usage["outputTokens"],
                      model_id, latency_ms)


def _tool_turn(message: dict, stop_reason: str, input_tokens: int, output_tokens: int,
               model_id: str, latency_ms: int, cached: bool = False) -> ToolTurn:
    content = message["content"]
    calls = [ToolCall(b["toolUse"]["toolUseId"], b["toolUse"]["name"], b["toolUse"]["input"])
             for b in content if "toolUse" in b]
    text = next((b["text"] for b in content if "text" in b), "").strip()
    return ToolTurn(message, stop_reason, calls, text, input_tokens, output_tokens, model_id, latency_ms, cached)
