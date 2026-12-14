"""Seam tests for HybridStore (FAISS + BM25) and GeminiClient error/retry handling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

from src.llm.gemini_client import GeminiClient, LLMUpstreamError, MissingAPIKeyError
from src.retrieval.hybrid_store import HybridStore
from src.schemas import ChunkRecord


def _fake_embed(text: str) -> list[float]:
    """Deterministic 8-dim unit vector emphasizing key textbook concepts."""
    vocab = [
        ("big data", "slow", "knn", "k-nearest", "kernel svm", "table a.1.1"),
        ("loan", "tree", "income", "debt", "approve", "reject", "figure 7.1.1"),
        ("ridge", "lasso", "zero", "weights", "penalty", "table 3.5.1"),
        ("house", "price", "area", "age", "40", "2.1", "worked example"),
        ("sigmoid", "logistic", "probability", "class"),
        ("bayes", "prior", "posterior", "likelihood"),
        ("gradient", "descent", "learning rate", "convex"),
        ("k-means", "cluster", "centroid", "pca"),
    ]
    lower = text.lower()
    vec = np.array([sum(1.0 for kw in group if kw in lower) for group in vocab], dtype="float32")
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        vec[0] = 1.0
        norm = 1.0
    return (vec / norm).tolist()


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="table_a11",
            content=(
                "Table A.1.1. k-nearest neighbours and Kernel SVM are slow to scale to big data."
            ),
            section="A.1 Algorithm Selection Guide",
            page=47,
            type="table",
            label="Table A.1.1",
        ),
        ChunkRecord(
            chunk_id="fig_711",
            content=(
                "Figure 7.1.1. Loan decision tree: Income > 40k and Debt ratio > 0.4 -> Reject."
            ),
            section="7.1 Decision Trees",
            page=33,
            type="figure",
            label="Figure 7.1.1",
        ),
        ChunkRecord(
            chunk_id="table_351",
            content="Table 3.5.1. Ridge sets weights to zero: no. Lasso sets weights to zero: yes.",
            section="3.5 Regularisation",
            page=18,
            type="table",
            label="Table 3.5.1",
        ),
        ChunkRecord(
            chunk_id="worked_house",
            content=(
                "Worked Example: Reading a fitted model. "
                "House prices intercept 40, 2.1 area, -1.5 age."
            ),
            section="3.2 Fitting by Least Squares",
            page=16,
            type="formula",
            label="Worked Example: Reading a fitted model",
        ),
        ChunkRecord(
            chunk_id="prose_sigmoid",
            content=(
                "Logistic regression uses the sigmoid function "
                "for binary classification probability."
            ),
            section="4.1 Logistic Regression",
            page=20,
            type="text",
            label="",
        ),
    ]


def test_hybrid_store_build_save_load_and_search(tmp_path: Path) -> None:
    """Persists FAISS+BM25 index to disk and retrieves top-3 hits for all 4 benchmark types."""
    chunks = _sample_chunks()
    embeddings = [_fake_embed(c.content) for c in chunks]
    store = HybridStore.build(
        chunks=chunks,
        embeddings=embeddings,
        embedding_model="fake-embed",
        pdf_sha256="abc123",
        figures_sha256="def456",
    )
    index_dir = tmp_path / "index"
    store.save(index_dir)

    reloaded = HybridStore.load(index_dir)
    assert len(reloaded.chunks) == len(chunks)
    assert reloaded.manifest["embedding_model"] == "fake-embed"

    queries = [
        ("Which algorithms are slow to scale to big data?", "table_a11"),
        ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "fig_711"),
        ("Does ridge regression set weights to exactly zero?", "table_351"),
        ("House-price model: 70 m2, 5 years old. Price?", "worked_house"),
    ]
    for query, expected_id in queries:
        hits = reloaded.search(query=query, query_embedding=_fake_embed(query), top_k=3)
        assert hits, f"Expected hits for {query}"
        assert hits[0].chunk.chunk_id == expected_id

    assert reloaded.search(query="anything", query_embedding=_fake_embed("x"), top_k=0) == []
    assert reloaded.search(query="anything", query_embedding=_fake_embed("x"), top_k=-1) == []

    with pytest.raises(ValueError):
        reloaded.search(query="bad dim", query_embedding=[1.0, 0.0], top_k=1)

    # Corrupt chunks.json count mismatch fails loudly on load
    (index_dir / "chunks.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="count mismatch"):
        HybridStore.load(index_dir)


def test_gemini_client_missing_api_key_fails_loudly() -> None:
    """Missing API key raises MissingAPIKeyError instead of making network calls."""
    with pytest.raises(MissingAPIKeyError):
        GeminiClient(api_key="   ")


def test_gemini_client_retries_503_and_caches_query_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient 503 retries and succeed; 404 fails fast; embed_query caches repeat calls."""
    monkeypatch.setattr("src.llm.gemini_client.time.sleep", lambda _s: None)
    client = GeminiClient(api_key="test-key", max_retries=2)

    embed_calls = 0

    def fake_embed_content(**_kwargs: object) -> object:
        nonlocal embed_calls
        embed_calls += 1
        if embed_calls == 1:
            raise errors.APIError(503, {"error": {"message": "busy"}}, None)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0])])

    monkeypatch.setattr(client._client.models, "embed_content", fake_embed_content)
    v1 = client.embed_query("ridge regression")
    v2 = client.embed_query("ridge regression")
    assert embed_calls == 2
    assert len(v1) == 2
    assert pytest.approx(v1[0], rel=1e-5) == 0.6
    assert v1 == v2

    # 404 fails immediately without retrying
    gen_calls = 0

    def fake_generate_404(**_kwargs: object) -> object:
        nonlocal gen_calls
        gen_calls += 1
        raise errors.APIError(404, {"error": {"message": "not found"}}, None)

    monkeypatch.setattr(client._client.models, "generate_content", fake_generate_404)
    with pytest.raises(LLMUpstreamError, match="status=404"):
        client.describe_figure(b"png", "Figure 1.1.1", "cap", "1.1 Sec", 5)
    assert gen_calls == 1

    # Malformed vision JSON wraps into LLMUpstreamError
    monkeypatch.setattr(
        client._client.models,
        "generate_content",
        lambda **_kw: SimpleNamespace(text="{not valid json"),
    )
    with pytest.raises(LLMUpstreamError, match="Invalid vision JSON"):
        client.describe_figure(b"png", "Figure 1.1.1", "cap", "1.1 Sec", 5)
