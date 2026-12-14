"""Seam-first API tests for FastAPI endpoints, error contracts, assets, and rate limiting."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import BaseModel

from src.config import Settings
from src.llm.gemini_client import LLMUpstreamError, LLMUsage
from src.qa.pipeline import GroundedDraft, MathSynthesis, QAPipeline
from src.retrieval.hybrid_store import HybridStore
from src.schemas import ChunkRecord


class _FakeLLMClient:
    """Lightweight edge fake implementing LLMClientProtocol."""

    def __init__(
        self,
        draft: GroundedDraft | None = None,
        synth_answer: str = "",
        raise_error: Exception | None = None,
    ) -> None:
        self.draft = draft
        self.synth_answer = synth_answer
        self.raise_error = raise_error
        self.embed_calls = 0
        self.generate_calls = 0

    def embed_query(self, query: str) -> list[float]:
        self.embed_calls += 1
        if self.raise_error is not None:
            raise self.raise_error
        if "price" in query.lower() or "70" in query:
            return [0.0, 1.0, 0.0]
        return [1.0, 0.0, 0.0]

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
    ) -> tuple[BaseModel, LLMUsage]:
        self.generate_calls += 1
        if self.raise_error is not None:
            raise self.raise_error
        if response_schema is MathSynthesis:
            return (
                MathSynthesis(
                    answer=self.synth_answer or "Predicted price is 179.5 thousand dollars."
                ),
                LLMUsage(prompt_tokens=80, completion_tokens=20, llm_calls=1),
            )
        assert self.draft is not None
        return self.draft, LLMUsage(prompt_tokens=150, completion_tokens=30, llm_calls=1)


def _build_fixture_store(tmp_path: Path) -> tuple[HybridStore, Settings]:
    """Create a real HybridStore, dummy PDF, and processed PNG asset in tmp_path."""
    pdf_file = tmp_path / "Machine_Learning_Essentials.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%test\n")

    figures_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"
    figures_dir.mkdir()
    tables_dir.mkdir()
    # Minimal 1x1 PNG header/bytes for static serving check
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    fig_png = figures_dir / "figure_7_1_1.png"
    fig_png.write_bytes(png_bytes)

    chunks = [
        ChunkRecord(
            chunk_id="chunk_fig_7_1_1",
            content=(
                "Figure 7.1.1: Loan approval decision tree. "
                "Income above 40k -> Debt ratio <= 0.45 Approve else Reject."
            ),
            section="7.1 Decision Trees",
            page=33,
            type="figure",
            label="Figure 7.1.1",
            image_path=str(fig_png),
        ),
        ChunkRecord(
            chunk_id="chunk_formula_3_2",
            content="Worked Example: Reading a fitted model. price = 40 + 2.1 * area - 1.5 * age",
            section="3.2 Linear Regression",
            page=16,
            type="formula",
            label="Worked Example: Reading a fitted model",
            markdown_preview="price = 40 + 2.1 * area - 1.5 * age",
        ),
        ChunkRecord(
            chunk_id="chunk_table_a_1_1",
            content="| Algorithm | Big Data |\n|---|---|\n| k-NN | Slow |",
            section="A.1 Algorithm Selection Guide",
            page=47,
            type="table",
            label="Table A.1.1",
            markdown_preview="| Algorithm | Big Data |\n|---|---|\n| k-NN | Slow |",
        ),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    store = HybridStore.build(
        chunks=chunks,
        embeddings=embeddings,
        embedding_model="gemini-embedding-001",
        pdf_sha256="pdfsha",
        figures_sha256="figsha",
    )
    settings = Settings(
        gemini_api_key="test-key-not-real",
        pdf_path=str(pdf_file),
        figures_image_dir=str(figures_dir),
        tables_image_dir=str(tables_dir),
        index_dir=str(tmp_path / "index"),
    )
    return store, settings


def test_healthz_ok(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    llm = _FakeLLMClient(
        draft=GroundedDraft(
            is_answerable=True,
            answer="Reject",
            cited_chunk_ids=["chunk_fig_7_1_1"],
        )
    )
    pipeline = QAPipeline(store=store, llm_client=llm)
    app = create_app(settings=settings, store=store, pipeline=pipeline)

    with TestClient(app) as client:
        resp = client.get("/healthz")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload == {
        "status": "ok",
        "pdf_loaded": True,
        "chunks_indexed": 3,
        "tables_count": 1,
        "figures_count": 1,
        "api_key_configured": True,
    }


def test_healthz_degraded_when_pdf_missing(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    missing_settings = settings.model_copy(update={"pdf_path": str(tmp_path / "missing.pdf")})
    app = create_app(settings=missing_settings, store=store)

    with TestClient(app) as client:
        resp = client.get("/healthz")

    assert resp.status_code == 503
    payload = resp.json()
    assert payload["status"] == "degraded"
    assert payload["pdf_loaded"] is False


def test_ask_returns_exact_two_key_contract_and_headers(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    llm = _FakeLLMClient(
        draft=GroundedDraft(
            is_answerable=True,
            answer="The applicant is rejected according to Figure 7.1.1.",
            cited_chunk_ids=["chunk_fig_7_1_1"],
        )
    )
    pipeline = QAPipeline(store=store, llm_client=llm)
    app = create_app(settings=settings, store=store, pipeline=pipeline)

    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "According to Figure 7.1.1, approve or reject?"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {"answer", "sources"}
    assert data["answer"] == "The applicant is rejected according to Figure 7.1.1."
    assert data["sources"] == [
        {
            "section": "7.1 Decision Trees",
            "page": 33,
            "type": "figure",
            "label": "Figure 7.1.1",
        }
    ]
    assert resp.headers["X-Request-ID"].startswith("req_")
    assert int(resp.headers["X-Latency-Ms"]) >= 0
    assert resp.headers["X-LLM-Calls"] == "1"
    assert resp.headers["X-Prompt-Tokens"] == "150"
    assert resp.headers["X-Completion-Tokens"] == "30"


def test_ask_empty_or_whitespace_question_returns_422(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    llm = _FakeLLMClient()
    pipeline = QAPipeline(store=store, llm_client=llm)
    app = create_app(settings=settings, store=store, pipeline=pipeline)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "   \n  "})

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "EMPTY_QUESTION"
    assert body["request_id"].startswith("req_")
    assert llm.embed_calls == 0
    assert llm.generate_calls == 0


def test_ask_invalid_json_returns_400(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    app = create_app(settings=settings, store=store)

    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )

    assert resp.status_code == 400
    body = resp.json()
    assert body["error_code"] == "INVALID_JSON"
    assert body["request_id"].startswith("req_")


def test_ask_missing_api_key_returns_503(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    no_key_settings = settings.model_copy(update={"gemini_api_key": ""})
    app = create_app(settings=no_key_settings, store=store, pipeline=None)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "What is k-NN?"})

    assert resp.status_code == 503
    body = resp.json()
    assert body["error_code"] == "MISSING_API_KEY"
    assert "test-key" not in body["detail"]


def test_ask_upstream_error_returns_503(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    llm = _FakeLLMClient(raise_error=LLMUpstreamError("Gemini quota exceeded (status=429)"))
    pipeline = QAPipeline(store=store, llm_client=llm)
    app = create_app(settings=settings, store=store, pipeline=pipeline)

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "What is k-NN?"})

    assert resp.status_code == 503
    body = resp.json()
    assert body["error_code"] == "LLM_UPSTREAM_ERROR"
    assert body["request_id"].startswith("req_")


def test_ask_detail_includes_telemetry_math_and_evidence_cards(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    llm = _FakeLLMClient(
        draft=GroundedDraft(
            is_answerable=True,
            answer="Draft",
            cited_chunk_ids=["chunk_formula_3_2"],
            math_expression="40 + 2.1 * 70 - 1.5 * 5",
        ),
        synth_answer="Predicted price = 179.5 thousand dollars.",
    )
    pipeline = QAPipeline(store=store, llm_client=llm)
    app = create_app(settings=settings, store=store, pipeline=pipeline)

    with TestClient(app) as client:
        resp = client.post(
            "/api/ask-detail",
            json={"question": "House price for 70 m2 flat that is 5 years old?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Predicted price = 179.5 thousand dollars."
    assert body["telemetry"]["llm_calls"] == 2
    assert body["telemetry"]["python_calculation"] == {
        "expression": "40 + 2.1 * 70 - 1.5 * 5",
        "result": 179.5,
        "formatted_steps": "40 + 2.1 * 70 - 1.5 * 5 = 179.5",
    }
    assert len(body["evidence_cards"]) == 1
    assert body["evidence_cards"][0]["label"] == "Worked Example: Reading a fitted model"
    assert body["evidence_cards"][0]["page"] == 16


def test_assets_serves_png_and_blocks_traversal(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    (tmp_path / "figures.json").write_text("{}", encoding="utf-8")
    app = create_app(settings=settings, store=store)

    with TestClient(app) as client:
        ok_resp = client.get("/api/assets/figures/figure_7_1_1.png")
        assert ok_resp.status_code == 200
        assert ok_resp.headers["content-type"] == "image/png"

        trav1 = client.get("/api/assets/figures/..%2Ffigures.json")
        assert trav1.status_code in (400, 404, 422)

        trav2 = client.get("/api/assets/figures/not_a_png.txt")
        assert trav2.status_code in (400, 404, 422)

        bad_cat = client.get("/api/assets/other/figure_7_1_1.png")
        assert bad_cat.status_code in (400, 404, 422)


def test_rate_limit_enforced(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    llm = _FakeLLMClient(
        draft=GroundedDraft(
            is_answerable=True,
            answer="Rejected.",
            cited_chunk_ids=["chunk_fig_7_1_1"],
        )
    )
    pipeline = QAPipeline(store=store, llm_client=llm)
    app = create_app(settings=settings, store=store, pipeline=pipeline, rate_limit_rpm=2)

    with TestClient(app) as client:
        r1 = client.post("/ask", json={"question": "Figure 7.1.1?"})
        r2 = client.post("/ask", json={"question": "Figure 7.1.1?"})
        r3 = client.post("/ask", json={"question": "Figure 7.1.1?"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert r3.json()["error_code"] == "LLM_UPSTREAM_ERROR"
    assert r3.headers["Retry-After"] == "5"


def test_root_serves_study_desk_html(tmp_path: Path) -> None:
    from src.main import create_app

    store, settings = _build_fixture_store(tmp_path)
    app = create_app(settings=settings, store=store)

    with TestClient(app) as client:
        resp = client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "question-input" in resp.text
    assert "Ask the book" in resp.text
