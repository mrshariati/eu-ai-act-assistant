"""Call a chat model through the Bedrock Converse API.

Converse works the same way for all Bedrock chat models, so CHAT_MODEL_ID can change
without code changes. Some models (gpt-oss, DeepSeek) return a reasoning block before
the answer, so we take the first block that has "text".
"""

from dataclasses import dataclass

from eu_ai_act_assistant.config import get_bedrock_client, get_settings


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str


def chat(system: str, user: str, model_id: str | None = None, max_tokens: int = 1024, client=None) -> ChatResult:
    model_id = model_id or get_settings().chat_model_id
    client = client or get_bedrock_client()
    response = client.converse(
        modelId=model_id,
        system=[{"text": system}],
        messages=[{"role": "user", "content": [{"text": user}]}],
        # temperature 0: the same question gives (almost) the same answer, which helps evaluation
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
    )
    content = response["output"]["message"]["content"]
    text = next((block["text"] for block in content if "text" in block), "")
    usage = response["usage"]
    return ChatResult(
        text=text.strip(),
        input_tokens=usage["inputTokens"],
        output_tokens=usage["outputTokens"],
        model_id=model_id,
    )
