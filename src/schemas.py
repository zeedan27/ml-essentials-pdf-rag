"""Canonical Pydantic schemas for API contracts, ingestion, and retrieval."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SourceType = Literal["text", "table", "figure", "formula"]


class SourceItem(BaseModel):
    """Provenance citation returned by POST /ask."""

    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    label: str = ""


class AskRequest(BaseModel):
    """Request payload for POST /ask and POST /api/ask-detail."""

    question: str

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Trim whitespace and reject empty or oversized questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace-only.")
        if len(cleaned) > 2000:
            raise ValueError("Question must be 2000 characters or fewer.")
        return cleaned


class AskResponse(BaseModel):
    """Exact 2-key grading response contract for POST /ask."""

    answer: str
    sources: list[SourceItem]


class MathResult(BaseModel):
    """Deterministic Python AST calculation result."""

    expression: str
    result: float
    formatted_steps: str


class TelemetryInfo(BaseModel):
    """Execution telemetry for the Playground UI and response headers."""

    request_id: str
    latency_ms: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    python_calculation: MathResult | None = None


class EvidenceCard(BaseModel):
    """Rich evidence payload for the Split Study Desk Source Folio."""

    label: str
    section: str
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    markdown_preview: str | None = None
    image_url: str | None = None
    caption: str = ""


class AskDetailResponse(BaseModel):
    """Extended response payload for POST /api/ask-detail."""

    answer: str
    sources: list[SourceItem]
    telemetry: TelemetryInfo
    evidence_cards: list[EvidenceCard] = Field(default_factory=list)


ErrorCode = Literal[
    "EMPTY_QUESTION",
    "INVALID_JSON",
    "PDF_UNREADABLE",
    "LLM_UPSTREAM_ERROR",
    "MISSING_API_KEY",
    "INTERNAL_ERROR",
]


class ErrorResponse(BaseModel):
    """Structured error payload without leaking secrets or stack traces."""

    detail: str
    error_code: ErrorCode
    request_id: str


class HealthResponse(BaseModel):
    """Readiness probe payload for GET /healthz."""

    status: Literal["ok", "degraded"]
    pdf_loaded: bool
    chunks_indexed: int
    tables_count: int
    figures_count: int
    api_key_configured: bool


class TableArtifact(BaseModel):
    """Extracted LaTeX booktabs table with intact rows, columns, and PNG crop."""

    table_id: str
    label: str
    caption: str
    section: str
    page: int = Field(..., ge=1, le=48)
    headers: list[str]
    rows: list[list[str]]
    markdown: str
    row_summaries: list[str]
    image_path: str


class FigureArtifact(BaseModel):
    """Extracted vector figure with 200-DPI PNG crop and optional vision summary."""

    figure_id: str
    label: str
    caption: str
    section: str
    page: int = Field(..., ge=1, le=48)
    image_path: str
    description: str = ""
    extracted_facts: list[str] = Field(default_factory=list)


class PageTextBlock(BaseModel):
    """Clean prose or formula block extracted from a PDF page."""

    page: int = Field(..., ge=1, le=48)
    section: str
    text: str
    y0: float


class ExtractedDocument(BaseModel):
    """Complete structured extraction output for the 48-page textbook."""

    total_pages: int
    tables: list[TableArtifact]
    figures: list[FigureArtifact]
    text_blocks: list[PageTextBlock]


class ChunkRecord(BaseModel):
    """Indexable chunk paired 1:1 with FAISS vector IDs."""

    chunk_id: str
    vector_id: int = -1
    content: str
    section: str
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    label: str = ""
    image_path: str | None = None
    markdown_preview: str | None = None
