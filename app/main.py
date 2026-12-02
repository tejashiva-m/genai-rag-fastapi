"""FastAPI RAG demo — /health, /ingest, /ask.

Flow (retrieval-augmented generation, demo level):
    1. POST /ingest  — embed a document and store it in the vector store.
    2. POST /ask     — embed the question, retrieve top-k similar documents,
                       and return them as grounded context with a simple
                       extractive answer (the best-matching passage).
    3. GET  /health  — liveness probe.

No LLM call is made: the "answer" is the retrieved passage itself, clearly
labelled as demo output. Swap `answer()` for a real LLM call (with
prompt + retrieved context) when you have an API key — see README.
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .vector_store import store

app = FastAPI(title="genai-rag-fastapi-demo")


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Document text to index")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to answer")
    top_k: int = Field(3, ge=1, le=10, description="Documents to retrieve")


@app.get("/health")
def health():
    return {"status": "ok", "documents_indexed": store.count()}


@app.post("/ingest", status_code=201)
def ingest(req: IngestRequest):
    doc = store.add(req.text)
    return {"ingested": doc, "documents_indexed": store.count()}


@app.post("/ask")
def ask(req: AskRequest):
    results = store.search(req.question, top_k=req.top_k)
    if not results:
        return {
            "question": req.question,
            "answer": "No documents indexed yet — ingest some text first.",
            "sources": [],
        }
    # Demo answer: the highest-ranked retrieved passage, quoted verbatim.
    # A production RAG system would pass these sources to an LLM here.
    return {
        "question": req.question,
        "answer": results[0]["text"],
        "answer_type": "demo-extractive (top retrieved passage, no LLM call)",
        "sources": results,
    }
