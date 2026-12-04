import json, os
import boto3
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()
bedrock = boto3.client("bedrock-runtime", region_name=os.environ["AWS_REGION"])

# 1. Chat model
reply = bedrock.converse(
    modelId=os.environ["CHAT_MODEL_ID"],
    messages=[{"role": "user", "content": [{"text": "Sag Hallo in einem Satz."}]}],
)
# take the first text block: some models (gpt-oss, DeepSeek) put a reasoning block first
text = next(b["text"] for b in reply["output"]["message"]["content"] if "text" in b)
print("Chat:", text)

# 2. Embedding model
emb = bedrock.invoke_model(
    modelId=os.environ["EMBED_MODEL_ID"],
    body=json.dumps({"inputText": "Hochrisiko-KI-System"}),
)
print("Embedding length:", len(json.loads(emb["body"].read())["embedding"]))

# 3. Vector database
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"]
)
print("Qdrant collections:", qdrant.get_collections())
