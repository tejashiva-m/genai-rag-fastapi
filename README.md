# GenAI RAG Demo — FastAPI

A small, working retrieval-augmented generation (RAG) demo in Python /
FastAPI. Ingest documents, ask a question, and get back the most relevant
passage with its retrieval score — the retrieval half of RAG, end to end,
with no API key and no external service.

> **Demo level only.** Embeddings are a deterministic hash-based stub and
> the vector store is in-memory. No LLM call is made, and this does **not**
> claim production GenAI, Amazon Bedrock, or MCP. Those belong in the
> production platform work on the resume, not in this demo.

## Stack

- **Python 3.12, FastAPI, Uvicorn, pytest**
- **RAG:** hash-based demo embeddings → in-memory vector store → cosine
  similarity ranking → extractive answer (top passage)
- **Delivery:** Dockerfile, docker-compose, GitHub Actions CI (tests + build)

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness probe + document count |
| POST | `/ingest` | `{"text": "..."}` — embed & store a document |
| POST | `/ask` | `{"question": "...", "top_k": 3}` — retrieve & answer |

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# http://localhost:8000/docs  (interactive Swagger UI)
```

Try it:

```bash
curl -X POST localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"text": "Terraform provisions AWS VPCs, subnets and EKS clusters."}'
curl -X POST localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"text": "Azure DevOps pipelines deploy to AKS across DEV, QAR, STAGE and PROD."}'
curl -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How do I provision AWS VPCs with Terraform?"}'
# -> answer is the Terraform passage, with sources + scores
```

Or with Docker:

```bash
docker compose up --build
pytest tests/ -v
```

## Structure

```
.
├── app/
│   ├── main.py          # /health, /ingest, /ask endpoints
│   ├── embeddings.py    # Demo hash-based embeddings (labelled stub)
│   └── vector_store.py  # In-memory vector store + cosine search
├── tests/test_api.py    # Ingest -> ask, empty-store, validation tests
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## How this becomes production RAG (the agentic-workflow sketch)

1. Replace `embeddings.py` with a real embedding model / API.
2. Replace the in-memory store with a vector DB (pgvector, OpenSearch,
   Azure AI Search) with persistence.
3. In `/ask`, pass the retrieved sources + question to an LLM with a
   grounding prompt, and return the LLM answer *with* its sources.
4. Add guardrails, logging, evaluation (retrieval precision), and CI/CD
   for the model/app — the MLOps/LLMOps pipeline pattern from the resume.

## What it proves (vs. my resume)

- **RAG / vector DB concepts** in working code: embed, store, retrieve,
  rank, ground an answer in sources.
- **FastAPI + Docker + CI:** the same app/CI pattern used for LLM-app
  delivery at DentaQuest.
- **Honest scoping:** demo-level labelling throughout — no production,
  Bedrock, or MCP claims.
