"""Seam tests for QAPipeline using real HybridStore and real AST math evaluator."""

from __future__ import annotations

from src.llm.gemini_client import LLMUsage
from src.qa.pipeline import GroundedDraft, MathSynthesis, QAPipeline
from src.retrieval.hybrid_store import HybridStore
from tests.test_hybrid_store import _fake_embed, _sample_chunks


class _FakeGeminiClient:
    """Lightweight network-edge fake returning scripted GroundedDraft / MathSynthesis."""

    def __init__(
        self,
        draft: GroundedDraft,
        synthesis: MathSynthesis | None = None,
        embed_override: list[float] | None = None,
    ) -> None:
        self._draft = draft
        self._synthesis = synthesis
        self._embed_override = embed_override
        self.seen_prompts: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        if self._embed_override is not None:
            return self._embed_override
        return _fake_embed(query)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[object],
    ) -> tuple[object, LLMUsage]:
        _ = system_prompt
        self.seen_prompts.append(user_prompt)
        if response_schema is MathSynthesis and self._synthesis is not None:
            return self._synthesis, LLMUsage(prompt_tokens=100, completion_tokens=30, llm_calls=1)
        return self._draft, LLMUsage(prompt_tokens=200, completion_tokens=50, llm_calls=1)


def _build_store() -> HybridStore:
    chunks = _sample_chunks()
    chunks[0] = chunks[0].model_copy(
        update={
            "image_path": "data/processed/tables/table_a_1_1.png",
            "markdown_preview": (
                "| Algorithm | Scales to big data |\n| --- | --- |\n| k-NN | slow |"
            ),
        }
    )
    chunks[1] = chunks[1].model_copy(
        update={"image_path": "data/processed/figures/figure_7_1_1.png"}
    )
    return HybridStore.build(
        chunks=chunks,
        embeddings=[_fake_embed(c.content) for c in chunks],
        embedding_model="fake-embed",
        pdf_sha256="abc",
        figures_sha256="def",
    )


def test_qa_pipeline_table_and_figure_provenance() -> None:
    """Returns verified SourceItems and asset URLs for table and figure hits."""
    store = _build_store()

    table_pipe = QAPipeline(
        store=store,
        llm_client=_FakeGeminiClient(
            GroundedDraft(
                is_answerable=True,
                answer="k-NN and Kernel SVM are slow to scale to big data.",
                cited_chunk_ids=["table_a11"],
            )
        ),
    )
    res_t = table_pipe.answer_question("Which algorithms are slow to scale to big data?", "req_1")
    assert len(res_t.sources) == 1
    assert res_t.sources[0].page == 47
    assert res_t.sources[0].type == "table"
    assert res_t.sources[0].label == "Table A.1.1"
    assert res_t.evidence_cards[0].image_url == "/api/assets/tables/table_a_1_1.png"

    fig_pipe = QAPipeline(
        store=store,
        llm_client=_FakeGeminiClient(
            GroundedDraft(
                is_answerable=True,
                answer="No, the loan is rejected because debt ratio > 0.45.",
                cited_chunk_ids=["fig_711"],
            )
        ),
    )
    res_f = fig_pipe.answer_question("Loan tree: income above 40k, debt ratio 0.5.", "req_2")
    assert len(res_f.sources) == 1
    assert res_f.sources[0].page == 33
    assert res_f.sources[0].type == "figure"
    assert res_f.sources[0].label == "Figure 7.1.1"
    assert res_f.evidence_cards[0].image_url == "/api/assets/figures/figure_7_1_1.png"


def test_qa_pipeline_executes_python_math_and_strips_hallucinated_citations() -> None:
    """Executes math_expression via AST sandbox, passes steps to synth, and accumulates tokens."""
    store = _build_store()
    fake = _FakeGeminiClient(
        draft=GroundedDraft(
            is_answerable=True,
            answer="Predicted price is 179.5 thousand dollars ($179,500).",
            cited_chunk_ids=["worked_house", "hallucinated_id_999"],
            math_expression="40 + 2.1 * 70 - 1.5 * 5",
        ),
        synthesis=MathSynthesis(
            answer="Using 40 + 2.1 * 70 - 1.5 * 5 = 179.5, the predicted price is $179,500."
        ),
    )
    pipe = QAPipeline(store=store, llm_client=fake)
    res = pipe.answer_question("House-price model: 70 m2, 5 years old. Price?", "req_3")
    assert res.telemetry.python_calculation is not None
    assert res.telemetry.python_calculation.result == 179.5
    assert "179.5" in res.answer
    assert res.telemetry.llm_calls == 2
    assert res.telemetry.prompt_tokens == 300
    assert res.telemetry.completion_tokens == 80
    assert "Worked Example: Reading a fitted model" in fake.seen_prompts[0]
    assert "179.5" in fake.seen_prompts[1]
    assert [s.label for s in res.sources] == ["Worked Example: Reading a fitted model"]


def test_qa_pipeline_confidence_floor_refuses_without_calling_llm() -> None:
    """Pre-LLM confidence floor refuses out-of-book queries with 0 LLM calls."""
    store = _build_store()
    orthogonal_vec = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    fake = _FakeGeminiClient(
        GroundedDraft(is_answerable=True, answer="Should never be called", cited_chunk_ids=[]),
        embed_override=orthogonal_vec,
    )
    pipe = QAPipeline(store=store, llm_client=fake)
    res = pipe.answer_question("What is the capital of France?", "req_floor")
    assert res.answer.lower().startswith("i don't know")
    assert res.sources == []
    assert res.telemetry.llm_calls == 0
    assert fake.seen_prompts == []


def test_qa_pipeline_refusal_guards_and_unsafe_math() -> None:
    """Refusal normalizes 'I don't know', hallucinated-only citations refuse, unsafe math notes."""
    store = _build_store()

    # is_answerable=False without "I don't know" prefix gets normalized
    refusal_pipe = QAPipeline(
        store=store,
        llm_client=_FakeGeminiClient(
            GroundedDraft(
                is_answerable=False,
                answer="Transformers are not in the book.",
                cited_chunk_ids=["table_a11"],
            )
        ),
    )
    res_r = refusal_pipe.answer_question("How do Transformers work?", "req_4")
    assert res_r.answer.startswith("I don't know.")
    assert res_r.sources == []
    assert res_r.evidence_cards == []

    # is_answerable=True with only hallucinated chunk_ids refuses cleanly
    uncited_pipe = QAPipeline(
        store=store,
        llm_client=_FakeGeminiClient(
            GroundedDraft(
                is_answerable=True,
                answer="Made up answer.",
                cited_chunk_ids=["nonexistent_chunk"],
            )
        ),
    )
    res_u_cite = uncited_pipe.answer_question("Does ridge set weights to zero?", "req_uncited")
    assert res_u_cite.answer.startswith("I don't know.")
    assert res_u_cite.sources == []

    # Unsafe math expression is flagged without crashing
    unsafe_math_pipe = QAPipeline(
        store=store,
        llm_client=_FakeGeminiClient(
            GroundedDraft(
                is_answerable=True,
                answer="House price model uses intercept 40.",
                cited_chunk_ids=["worked_house"],
                math_expression="__import__('os').system('echo pwn')",
            )
        ),
    )
    res_u = unsafe_math_pipe.answer_question("House-price model: 70 m2, 5 years old.", "req_5")
    assert res_u.telemetry.python_calculation is None
    assert "Python arithmetic verification could not be run" in res_u.answer
    assert len(res_u.sources) == 1
