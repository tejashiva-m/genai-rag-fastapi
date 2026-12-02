"""Demo embeddings — hash-based, no API key, no external model.

This is a *demo-only* stand-in for a real embedding model (e.g. a
sentence-transformer or a managed embedding API). It maps text to a fixed
deterministic vector so the RAG retrieval flow — embed -> store -> cosine
search -> rank — can be exercised end to end without any credentials.

Do NOT present this as a production embedding model.
"""
import hashlib
import math

DIM = 512  # Wide enough that unrelated words rarely share a bucket
# (at DIM=64, hash collisions made unrelated passages rank too highly).


def embed(text: str, dim: int = DIM) -> list[float]:
    """Deterministic pseudo-embedding: hash words into `dim` buckets."""
    vec = [0.0] * dim
    for word in text.lower().split():
        h = int(hashlib.sha256(word.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)
