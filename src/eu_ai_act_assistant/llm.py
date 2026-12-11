"""Call a chat model through the Bedrock Converse API.

Converse works the same way for all Bedrock chat models, so CHAT_MODEL_ID can change
without code changes. Some models (gpt-oss, DeepSeek) return a reasoning block before
the answer, so we take the first block that has "text".

With a cache (evaluation runs), a call with exactly the same model, limits and prompts is
read from eval/cache/chat.jsonl instead of calling Bedrock. The cached result keeps the
original tokens and latency, so cost and latency reports stay realistic.
"""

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
