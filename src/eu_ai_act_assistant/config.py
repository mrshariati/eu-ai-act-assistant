"""All settings in one place, loaded from .env (see .env.example for the keys).

get_settings() reads the environment once and caches the result. Unit tests build a
Settings object by hand instead, so they don't need a .env file.
"""

import os
from dataclasses import dataclass
from functools import lru_cache

import boto3
from botocore.config import Config
from dotenv import load_dotenv

# Prices in USD per 1 million tokens: (input, output). Embedding models have no output.
# Source: AWS Price List API, eu-north-1, on-demand standard tier (chat models: 10 December 2026).
PRICES_PER_MILLION_TOKENS: dict[str, tuple[float, float]] = {
    "amazon.titan-embed-text-v2:0": (0.02, 0.0),
    "intfloat/multilingual-e5-small": (0.0, 0.0),  # runs locally
    "qwen.qwen3-235b-a22b-2507-v1:0": (0.22, 0.88),
    "openai.gpt-oss-120b-1:0": (0.15, 0.60),
    "amazon.nova-lite-v1:0": (0.065, 0.26),
}

# EMBED_PROVIDER=onnx: local model with its own collection. Both are fixed on purpose: indexing
# deletes the collection first, so QDRANT_COLLECTION from .env must never point e5 at the Titan index.
E5_MODEL = "intfloat/multilingual-e5-small"
E5_COLLECTION = "ai_act_e5_small"

DEFAULT_CHAT_MODEL = "qwen.qwen3-235b-a22b-2507-v1:0"


@dataclass(frozen=True)
class Settings:
    aws_region: str
    embed_provider: str  # "bedrock" (Titan V2) or "onnx" (multilingual-e5-small, local)
    embed_model_id: str
    chat_model_id: str
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    # Separate from the chat model: another chat model then still gets the same search results.
    translate_model_id: str = DEFAULT_CHAT_MODEL


def _required(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(f"Setting {key} is missing. Add it to .env (see .env.example).")
    return value


@lru_cache
def get_settings() -> Settings:
    load_dotenv()
    provider = os.environ.get("EMBED_PROVIDER") or "bedrock"
    if provider not in ("bedrock", "onnx"):
        raise RuntimeError(f"EMBED_PROVIDER must be 'bedrock' or 'onnx', not {provider!r}.")
    local = provider == "onnx"
    return Settings(
        aws_region=_required("AWS_REGION"),
        embed_provider=provider,
        embed_model_id=E5_MODEL if local else os.environ.get("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
        chat_model_id=os.environ.get("CHAT_MODEL_ID", DEFAULT_CHAT_MODEL),
        qdrant_url=_required("QDRANT_URL"),
        qdrant_api_key=_required("QDRANT_API_KEY"),
        qdrant_collection=E5_COLLECTION if local else os.environ.get("QDRANT_COLLECTION", "ai_act_titan_v2"),
        translate_model_id=os.environ.get("TRANSLATE_MODEL_ID") or DEFAULT_CHAT_MODEL,
    )


@lru_cache
def get_bedrock_client():
    """One Bedrock runtime client for the whole process (credentials come from AWS_PROFILE).

    The Free plan has low request quotas. "adaptive" retries wait longer after each
    ThrottlingException and slow the client down, instead of failing after 2 retries."""
    retry_config = Config(retries={"max_attempts": 10, "mode": "adaptive"})
    return boto3.client("bedrock-runtime", region_name=get_settings().aws_region, config=retry_config)


def estimate_cost(model_id: str, input_tokens: int, output_tokens: int = 0) -> float | None:
    """Cost in USD, or None if we don't know the model's price."""
    prices = PRICES_PER_MILLION_TOKENS.get(model_id)
    if prices is None:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000
