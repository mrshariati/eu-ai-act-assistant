"""Turn text into vectors with Amazon Titan Text Embeddings V2 on Bedrock.

`kind` says whether a text is a chunk ("passage") or a question ("query"). Titan ignores it,
but the e5 ONNX model (Day 3) needs the prefixes "passage: " and "query: ", so callers pass it now.
"""

import json
from dataclasses import dataclass
from typing import Literal

from eu_ai_act_assistant.config import get_bedrock_client, get_settings

DIMENSIONS = 1024


@dataclass
class Embedding:
    vector: list[float]
    tokens: int  # input tokens, for cost tracking


def embed(text: str, kind: Literal["passage", "query"], client=None) -> Embedding:
    settings = get_settings()
    if settings.embed_provider != "bedrock":
        raise NotImplementedError(f"EMBED_PROVIDER={settings.embed_provider} is not supported yet")
    client = client or get_bedrock_client()
    response = client.invoke_model(
        modelId=settings.embed_model_id,
        body=json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True}),
    )
    body = json.loads(response["body"].read())
    return Embedding(vector=body["embedding"], tokens=body["inputTextTokenCount"])
