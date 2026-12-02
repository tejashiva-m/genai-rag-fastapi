from fastapi.testclient import TestClient

from app.main import app
from app.vector_store import store

client = TestClient(app)


def setup_function():
    store.clear()


def test_health_reports_zero_documents_initially():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["documents_indexed"] == 0


def test_ingest_then_ask_returns_matching_passage():
    client.post("/ingest", json={"text": "Terraform provisions AWS VPCs, subnets and EKS clusters."})
    client.post("/ingest", json={"text": "Azure DevOps pipelines deploy to AKS across DEV, QAR, STAGE and PROD."})

    resp = client.post("/ask", json={"question": "How do I provision AWS VPCs with Terraform?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "Terraform" in body["answer"]
    assert len(body["sources"]) == 2
    assert body["sources"][0]["score"] >= body["sources"][1]["score"]


def test_ask_with_no_documents_is_honest():
    resp = client.post("/ask", json={"question": "Anything?"})
    assert resp.status_code == 200
    assert resp.json()["sources"] == []
    assert "No documents indexed" in resp.json()["answer"]


def test_ingest_rejects_empty_text():
    resp = client.post("/ingest", json={"text": ""})
    assert resp.status_code == 422
