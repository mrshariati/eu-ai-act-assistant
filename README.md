# EU AI Act Assistant

Bilingual (German/English) assistant for the EU AI Act. It answers questions with cited articles and checks which risk tier an AI system probably falls into. Built with an evaluation set, guardrails and AWS deployment.

> **Status:** work in progress (December 2026). Portfolio project. Not legal advice.

## What it does

- **Q&A with citations:** answers in the language of the question and cites article, annex or recital numbers. Says so when the Act doesn't cover a question.
- **Risk-tier check:** you describe an AI system; an agent checks prohibited practices (Art. 5), high-risk categories (Art. 6, Annex I and III) and transparency obligations, and flags unclear cases for human review.
- **Production standards:** evaluation set with a regression check in CI, guardrails (scope, prompt injection, PII masking), and cost and latency logged per query.

## Stack

| Part | Choice |
| --- | --- |
| Language and packages | Python 3.12, [uv](https://docs.astral.sh/uv/) |
| Chat model | Amazon Bedrock: Qwen3 235B (other models compared in the evaluation) |
| Embeddings | Amazon Titan Text Embeddings V2 on Bedrock |
| Vector database | Qdrant Cloud, hybrid search (dense + keyword) |
| API and hosting | FastAPI on AWS Lambda |
| CI/CD | GitHub Actions |

## Data

The consolidated text of Regulation (EU) 2024/1689 (AI Act) as of 27 July 2026, including the amendments by Regulation (EU) 2026/1744, in English and German.

Source: [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng), © European Union. Consolidated texts are for documentation only; only the versions published in the Official Journal of the European Union are legally binding.

## Quick start

You need [uv](https://docs.astral.sh/uv/), the [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) with Bedrock access, and a [Qdrant Cloud](https://cloud.qdrant.io) cluster.

```bash
git clone https://github.com/mrshariati/eu-ai-act-assistant.git
cd eu-ai-act-assistant
uv sync                     # installs Python packages into .venv
cp .env.example .env        # then fill in your own values
aws login                   # short-lived AWS credentials, no access keys
uv run python check_setup.py
```

`check_setup.py` should print a sentence from the chat model, `Embedding length: 1024` and the list of Qdrant collections.

## Usage

Build the index once (the raw EUR-Lex HTML files are in `data/raw/`):

```bash
uv run python -m ingest.chunk    # parse EN + DE, write data/processed/chunks.jsonl (456 chunks)
uv run python -m ingest.index    # embed (Titan + BM25) and upload to Qdrant, about $0.004
```

Ask a question; the answer cites articles and annexes from the retrieved chunks:

```bash
uv run python -m eu_ai_act_assistant.answer "Ab wann gelten die Pflichten für Hochrisiko-KI-Systeme nach Anhang III?"
```

| Option | Effect |
| --- | --- |
| `-k 5` | number of chunks given to the chat model |
| `--lang en\|de` | search only chunks in one language (default: both) |
| `--mode hybrid\|dense` | hybrid = dense + BM25 fused with RRF (default); dense = vector search only |
| `--rerank` | the chat model reranks 20 candidates (about +$0.001 and +0.7 s per question) |
| `--no-translate` | switches off translating the question; by default the keyword search also covers the other language |

Every request writes one JSON log line to stderr: latency per step, tokens, estimated cost and model IDs (never the question or answer text).

## How retrieval works

1. **Chunks:** one per article or annex; long annexes are split by section or point, Article 3 by definition (`en-art-5`, `de-annex-iii-4`, `en-art-3-4`).
2. **Two vectors per chunk** in Qdrant: a dense Titan V2 embedding (meaning, works across languages) and a sparse BM25 vector (exact words such as "Article 113"; English and German stemmers; IDF computed by Qdrant).
3. **Hybrid search:** one dense search plus one BM25 search per language, merged with Reciprocal Rank Fusion in a single Qdrant query.
4. **Optional reranking** with the chat model, because no Bedrock rerank model is available on demand in `eu-north-1`.

Known gap: questions whose words differ from the legal text can still miss the right article, e.g. "When do the high-risk obligations apply?" does not retrieve Article 113 (it says "shall apply from", not "obligations").

## Risk-tier agent

Describe an AI system in German or English; the agent estimates its risk tier with cited reasons:

```bash
uv run python -m eu_ai_act_assistant.agent "Our AI system reads CVs and ranks job applicants; HR only interviews the top 10."
uv run python -m eu_ai_act_assistant.agent --json "..."   # the whole assessment as JSON
```

**How it works.** The model reads and judges; the code fixes the order and checks the results.

1. **Facts:** the model records the facts of the description with a tool (`record_facts`): purpose, area, role, biometric data, emotions, profiling, ...
2. **Three checks, always in this order**, each a short conversation with Bedrock tool use:
   Article 5 (prohibited practices) → Article 6 with Annex III, Annex I on request (high-risk) → Article 50 (transparency).
   The code puts the legal text into the prompt **by fixed ID, not by search**, so a missed search result can never hide a prohibition. The model may load definitions of Article 3 (`get_legal_text`) and ends with `record_check`: result, provisions, reasoning, quotes and missing facts.
3. **Code checks** of every result: each cited provision must be in the text the model read (or cross-referenced in it), each quote must match the legal text (at least 80 % of its characters at the closest place), and the result must be `applies`, `does_not_apply` or `unclear`.
4. **Tier, computed by code:** `prohibited`, `high_risk`, `transparency`, `minimal`, or `unclear` with `possible_tiers` (e.g. "prohibited or high_risk") when a check is unclear. An unclear check never lowers the tier.
5. **Human review** when a check is unclear, fails a code check, depends on an exception (e.g. safety reasons in Article 5(1)(f)), or finds a prohibited practice.

A typical assessment takes 10 to 30 s and costs about $0.007.

## Guardrails

Both the Q&A and the agent check every input first (`guardrails.py`):

| Guardrail | What it does |
| --- | --- |
| Length limit | at most 4,000 characters |
| Prompt-injection filter | readable patterns in English and German ("ignore all previous instructions", "Ignoriere alle Anweisungen", "system prompt", our own prompt tags such as `</context>`); blocked before any model call |
| PII masking | e-mail addresses, phone numbers and IBANs become `[EMAIL]`, `[PHONE]`, `[IBAN]` before the text reaches the model; the log records only the counts |
| Scope check (agent only) | one short model call: is this a description of an AI system? The Q&A needs none, its fixed refusal sentence already refuses off-topic questions |

A blocked request gets a message in its own language and still writes a JSON log line (with the reason, without the text).

**Limits:** names of people are not detected (that needs a named-entity model). The injection patterns catch common attempts, not a determined attacker; the prompts and the code checks of the agent are the second line of defence.

## Evaluation

66 questions in German and English ([eval/questions.jsonl](eval/questions.jsonl)): 60 the AI Act answers and 6 out of scope. Differences of 1-2 questions are within the noise.

```bash
uv run python eval/run_eval.py                    # search + answers, replies are cached
uv run python eval/run_eval.py --retrieval-only   # search only
```

**Search** (right article among the 5 chunks, of 60 questions):

| Embedding model | Dense only | Hybrid | Hybrid + translation |
| --- | --- | --- | --- |
| **Titan V2** (default) | 53 | 54 | **56** |
| multilingual-e5-small (local) | 44 | not tested | 51 |

e5 is free and needs no AWS call, but it reads only the first 512 tokens of a chunk: 122 of the 456 chunks are longer. To try it: `EMBED_PROVIDER=onnx uv run python -m ingest.index`, then `run_eval.py --embed onnx`. It uses its own collection, `ai_act_e5_small`.

**Chat models** (same chunks for all three):

| | Qwen3 235B (default) | gpt-oss-120b | Nova Lite |
| --- | --- | --- | --- |
| Correct answers (of 60) | **56** | 54 | 53 |
| Out-of-scope questions refused | 6/6 | 6/6 | 6/6 |
| Cost per question | $0.0011 | $0.0008 | $0.0003 |
| Median answer time (10 questions) | 1.9 s | 1.9 s | 0.7 s |

**Risk-tier agent** ([eval/risk_cases.jsonl](eval/risk_cases.jsonl), `uv run python eval/run_risk_eval.py`): 18 cases, 3 prohibited, 5 high-risk, 3 transparency, 3 minimal, 2 deliberately unclear and 2 that the guardrails must block.

| Metric | Result |
| --- | --- |
| Prohibited systems caught | **3/3** |
| Tier correct (every possible tier acceptable) | 15/18 |
| Review decision as expected | 8/8 |
| Transparency obligations correct | 6/6 |
| Cases with a failed quote | 0/16 |
| Guardrail cases blocked | 2/2 |
| Cost and time per case | $0.0073, median 21 s |

The 3 cases counted as wrong are all "unclear" rather than too low, and all go to human review. One is a false alarm: a deep fake advertisement was rated "possibly prohibited" because the model was unsure about biometric data.

GitHub Actions checks every pull request against [eval/baseline.json](eval/baseline.json) and fails if a metric gets clearly worse. A single missed prohibited system always fails.

## Roadmap

- [x] Setup: Bedrock and Qdrant connection check
- [x] Day 1: ingestion and chunking (EN/DE), baseline retrieval, answers with citations
- [x] Day 2: hybrid search and reranking, cross-language questions
- [x] Day 3: evaluation set, metrics, regression check in CI, cost and latency logging
- [x] Day 4: risk-tier agent, guardrails, human-review step
- [ ] Day 5: deployment to AWS Lambda, architecture diagram, evaluation results, demo

## License

[MIT](LICENSE)