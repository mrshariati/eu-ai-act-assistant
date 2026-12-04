# CLAUDE.md – EU AI Act Assistant

## Project

Bilingual (German/English) RAG assistant and risk-tier agent over the consolidated EU AI Act: Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744, consolidated version of 27 July 2026. It is a portfolio project that shows production standards for an LLM application: evaluation with a regression check in CI, guardrails, cost and latency tracking, and AWS deployment.

## How to work with me

- I am new to cloud and LLM applications. Work in small steps. For every new file, explain in 2–3 sentences what it does and why. I must be able to explain and change every line in a pair-programming interview.
- Before a larger change, show a short plan and wait for my OK.
- Prefer simple, readable code over clever abstractions. Build retrieval and the agent loop directly with `boto3` (Bedrock Converse API, including tool use) and `qdrant-client`. No LangChain or LlamaIndex unless I ask.
- Ask before adding a dependency. Add packages with `uv add` (dev tools: `uv add --dev`). Never use `pip install`.
- Run the tests after each change: `uv run pytest`.

## Environment

- Development runs in the dev container (`.devcontainer/`). AWS login happens on the host (`aws login --profile euaiact`); the container uses the mounted `~/.aws`. If AWS calls fail with expired credentials, tell me to log in again on the host; don't try to log in yourself.
- Python 3.12, managed with uv. Run everything with `uv run ...`.
- AWS credentials come from `aws login` (the profile is set in `AWS_PROFILE`). No access keys anywhere.
- AWS Region: `eu-north-1` (Stockholm). The account is on the AWS Free plan: only models listed as `ON_DEMAND` in `eu-north-1` work. Never use cross-Region inference profiles.
- Settings live in `.env`. **Never open, print or commit `.env`.** `.env.example` lists the keys without values; when you add a setting, add it there too. Load settings in one place (`config.py`) with `python-dotenv`.
- Current settings: `AWS_REGION`, `EMBED_MODEL_ID`, `CHAT_MODEL_ID`, `QDRANT_URL`, `QDRANT_API_KEY`.
- `check_setup.py` tests the connections to Bedrock and Qdrant and must keep working.

## Stack

| Part | Choice |
| --- | --- |
| Chat model | Bedrock Converse API. `CHAT_MODEL_ID`, default `qwen.qwen3-235b-a22b-2507-v1:0`. The model is a setting; code must also work with models that return a reasoning block first (take the first `text` block). |
| Embeddings | Amazon Titan Text Embeddings V2, `amazon.titan-embed-text-v2:0`, 1024 dimensions, normalized. Make the provider a setting `EMBED_PROVIDER=bedrock\|onnx`; `onnx` = multilingual-e5-small via fastembed or onnxruntime, with the prefixes `passage: ` for chunks and `query: ` for questions. |
| Vector database | Qdrant Cloud free cluster (1 GB RAM, Frankfurt). One collection per embedding model (e.g. `ai_act_titan_v2`). Named vectors: dense plus sparse BM25 for hybrid search. |
| API | FastAPI, deployed to AWS Lambda (Python 3.12, arm64) with Mangum and a Function URL. |
| CI/CD | GitHub Actions. |

## Data

- `data/raw/ai_act_en.html` and `data/raw/ai_act_de.html`: consolidated text, CELEX `02024R1689-20260727`, from EUR-Lex. Public data only.
- The consolidated text has no recitals. Recitals are optional and come from the original text (CELEX `32024R1689`, version date 2024-07-12).
- One chunk = one article or one annex. Split very long annexes by section or point and keep the number. Stable IDs, e.g. `en-art-5`, `de-annex-iii`.
- Payload per chunk: `doc_type` (article, annex, recital), `number`, `title`, `chapter`, `language`, `version_date`, `source_url`, `text`.

## Repo layout

```
src/eu_ai_act_assistant/   config.py, embeddings.py, retrieval.py, llm.py, answer.py, agent.py, guardrails.py, api.py
ingest/                    download, parse, chunk, index
eval/                      questions.jsonl, run_eval.py, results/
tests/
infra/
.github/workflows/
```

`uv init` created a `main.py`; replace it with this layout on Day 1.

## Rules for answers

- Answer in the language of the question.
- Cite article, annex or recital numbers only from the retrieved chunks. Never invent article numbers.
- If the retrieved text does not cover the question, say so instead of guessing.
- Answers follow the consolidated 2026 text (for example the changed application dates for high-risk obligations).
- Every answer includes a short "not legal advice" note.

## Logging

Every request writes one JSON log line: request ID, latency (retrieval, LLM, total), input and output tokens (from the Converse `usage` field), estimated cost (prices per model in config), model IDs and the number of chunks used. Never log secrets or personal data.

## 5-day plan

| Day | Deliverable |
| --- | --- |
| 1 | Download, parse and chunk the EN and DE text with metadata; index into Qdrant (dense); baseline retrieval; answers with citations from a small CLI; tests for the parser. |
| 2 | Hybrid search (dense + BM25 sparse, fusion), reranking, cross-language questions (German question → English text and the reverse). |
| 3 | Evaluation set of about 50 hand-checked questions (DE + EN) with expected articles, plus out-of-scope questions. Metrics: recall@k, answer correctness, citation accuracy, refusal rate, cost, p50/p95 latency. GitHub Actions runs the evaluation on every pull request and fails on regression against a baseline file. Compare 2–3 chat models and Titan vs. e5 ONNX. |
| 4 | Risk-tier agent with tools (Converse tool use): extract facts → check prohibited practices (Art. 5) → check high-risk (Art. 6, Annex I and III) → transparency obligations (Art. 50) → tier plus cited reasoning. Unclear cases are flagged for human review. Guardrails: scope check, prompt-injection filter, PII masking. |
| 5 | FastAPI (`/ask`, `/risk-tier`, `/health`, a simple HTML page at `/`, Swagger at `/docs`). Deploy to Lambda with GitHub Actions (OIDC, no stored keys). Demo protection: demo key header, maximum answer length, daily request limit, `DEMO_ENABLED` kill switch. README with architecture diagram, evaluation results, cost per query and limitations. |

## Git workflow

- One branch per day (`day-1-ingestion`, `day-2-hybrid-search`, …), merged into `main` through a pull request (squash and merge).
- Check `git status` before every commit: `.env` must never appear.
- Commit messages start with the day, e.g. `Day 2: hybrid search and reranking`.

## Cost and safety

- Never create resources that bill by the hour: no EC2, NAT gateways, OpenSearch, SageMaker endpoints or RDS.
- All AWS resources in `eu-north-1`.
- Unit tests mock Bedrock and Qdrant; real calls only in the evaluation run and `check_setup.py`.
- Cache embeddings of the evaluation questions so repeated runs don't pay twice.
