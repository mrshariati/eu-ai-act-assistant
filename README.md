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

## Roadmap

- [x] Setup: Bedrock and Qdrant connection check
- [ ] Day 1: ingestion and chunking (EN/DE), baseline retrieval, answers with citations
- [ ] Day 2: hybrid search and reranking, cross-language questions
- [ ] Day 3: evaluation set, metrics, regression check in CI, cost and latency logging
- [ ] Day 4: risk-tier agent, guardrails, human-review step
- [ ] Day 5: deployment to AWS Lambda, architecture diagram, evaluation results, demo

## License

[MIT](LICENSE)