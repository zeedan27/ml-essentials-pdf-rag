# System Architecture

This document explains the ingestion, retrieval, calculation, and safety architecture of the *Machine Learning Essentials* PDF RAG chatbot, along with the engineering tradeoffs made for accuracy on a 48-page technical textbook.

---

## High-Level Data Flow

![System Architecture](assets/architecture.svg)

```mermaid
flowchart TD
    subgraph Offline["Offline Ingestion & Indexing (tools/build_index.py)"]
        PDF["Machine_Learning_Essentials.pdf (48 pages)"] --> EXT["PyMuPDF Extractor (src/ingest/pdf_extractor.py)"]
        EXT -->|"15 Booktabs Tables + PNGs"| CHK["Structure-Aware Chunker (213 atomic chunks)"]
        EXT -->|"18 Vector Figures (200-DPI PNGs)"| VIS["Gemini Vision Cache (data/processed/figures.json)"]
        VIS --> CHK
        EXT -->|"Prose, Definitions, Worked Examples"| CHK
        CHK -->|"Batched Embeddings (gemini-embedding-001)"| IDX["HybridStore (FAISS IndexFlatIP + BM25Okapi)"]
    end

    subgraph Online["Online Query Path (POST /ask & POST /api/ask-detail)"]
        REQ["AskRequest (1..2000 chars)"] --> LIM["Sliding-Window Rate Limiter"]
        LIM --> EMB["Query Embedding (LRU cached)"]
        EMB --> RRF["Hybrid Search (FAISS + BM25 RRF, top_k=6)"]
        RRF --> FLOOR{"Confidence Floor: dense >= 0.38 or bm25 >= 1.5?"}
        FLOOR -->|No| REFUSE["I don't know + sources=[] (0 LLM calls)"]
        FLOOR -->|Yes| GEN["Gemini Grounded JSON (GroundedDraft)"]
        GEN -->|"math_expression present"| AST["Sandboxed Python AST Evaluator"]
        AST --> SYNTH["Gemini Math Synthesis (exact Python result)"]
        GEN -->|"No math"| FILTER["Post-Generation Citation Filter"]
        SYNTH --> FILTER
        FILTER --> RESP["AskResponse {answer, sources} + Telemetry Headers"]
    end
```

---

## Core Design Decisions

### 1. Coordinate-Based Booktabs Table & Vector Figure Extraction
Empirical inspection of `Machine_Learning_Essentials.pdf` revealed two structural challenges that break naive PDF pipelines:
- **Borderless LaTeX Booktabs Tables (`15` total):** Tables use horizontal top, mid-header, and bottom vector rules with zero vertical borders. Standard extractors (`pdfplumber.extract_tables()` and `fitz.find_tables()`) misparsed plot legends as tables or returned empty results (e.g., `Table A.1.1` on PDF p. 47).
  - *Solution:* `src/ingest/pdf_extractor.py` detects `^Table\s+([A-Z0-9]+\.[0-9]+\.[0-9]+)\.\s+`, locates the three horizontal vector rules below the caption, clusters column headers, and splits rows using whitespace-gutter coordinates into intact GitHub-Flavored Markdown tables, row-by-row summaries, and 200-DPI PNG crops.
- **4-Page Printed Offset (`-4`):** Printed page numbers lag PDF page indices by 4 (e.g., PDF p. 47 prints `43`). All extraction, chunking, and citation schemas strictly enforce **1-based PDF page numbers (`1..48`)** derived from PyMuPDF page indices and TOC bookmarks.

### 2. Pre-Computed Vision Figure Cache
The textbook contains `18` vector-drawn figures (`Figure 1.5.1` through `Figure 9.3.1`), including decision trees (`Figure 7.1.1`) and workflow diagrams (`Figure 1.5.1`) where text labels float inside vector graphics.
- Rather than running expensive Vision API calls at query time, `tools/build_index.py` crops each figure at 200 DPI, transcribes its visual structure and facts once via `gemini-3.5-flash-lite` Vision, and commits [`data/processed/figures.json`](data/processed/figures.json) plus the PNGs to the repository.
- *Tradeoff:* Slightly larger repository footprint (~1.8 MB of PNGs) in exchange for fast, deterministic runtime retrieval and zero Vision dependency for evaluators.

### 3. Structure-Aware Atomic Chunking
In `src/ingest/chunker.py`, tables, figure descriptions, display formulas, and `Worked Example` blocks are **never split across chunk boundaries**. Each table or figure becomes a single atomic `ChunkRecord` with its canonical TOC section title, 1-based PDF page, label, and asset path (`213` chunks total). Prose paragraphs are grouped within sections with bounded overlap.

### 4. Hybrid Retrieval (FAISS + BM25 + RRF)
Pure dense embeddings often under-rank exact identifier queries such as `"Table A.1.1"` or `"Figure 7.1.1"`. `HybridStore` (`src/retrieval/hybrid_store.py`) combines:
- **Dense:** `FAISS IndexFlatIP` over L2-normalized `gemini-embedding-001` (`3072`-dim) vectors.
- **Lexical:** `BM25Okapi` with a custom tokenizer preserving dotted labels (`a.1.1`, `7.1.1`) and hyphenated terms (`k-nn`, `k-means`).
- **Fusion:** Reciprocal Rank Fusion (`1 / (60 + rank)`) with exact label-match boosting when a query explicitly names a table or figure.

### 5. Deterministic Python AST Math Sandbox
LLMs frequently make subtle arithmetic mistakes when substituting values into formulas. When a question requires calculation, the first-pass `GroundedDraft` emits a pure numeric `math_expression` (e.g., `40 + 2.1 * 70 - 1.5 * 5`).
- `src/math_eval.py` parses the expression with `ast.parse(..., mode="eval")` and evaluates **only** numeric literals, basic arithmetic (`+`, `-`, `*`, `/`, `//`, `%`, `**`), unary `+/-`, and whitelisted `math` functions (`sqrt`, `exp`, `log`, `log2`, `log10`, `abs`, `round`, `min`, `max`, `pow`).
- Security bounds: `<= 150` AST nodes, `abs(exponent) <= 1000`, and no attribute access, variables, or `eval()`/`exec()`.
- A second bounded synthesis call incorporates the exact Python result into the final prose answer.

### 6. Hallucination, Security & Quota Guardrails
- **Dual Confidence Floor:** If `max(dense_score) < 0.38` and `max(bm25_score) < 1.5`, the pipeline refuses immediately without calling Gemini (`llm_calls = 0`).
- **Post-Generation Citation Filter:** Every `SourceItem` returned in `AskResponse.sources` must match a retrieved `chunk_id` from the current search; if all cited IDs are invalid or the answer starts with `"I don't know"`, `sources` is forced to `[]`.
- **Path Containment & Rate Limiting:** `/api/assets/{category}/{filename}` validates `^[A-Za-z0-9_.-]+\.png$` and `Path.is_relative_to(allowed_root)`. `POST /ask` and `POST /api/ask-detail` are guarded by a thread-safe sliding-window rate limiter (`30` RPM default) and `20s` per-call Gemini timeouts with exponential backoff on `429`/`503`.

---

## Known Limitations & Future Improvements
- **Single-Book Scope:** Index storage (`FAISS` + `chunks.json`) is optimized for a single textbook (~213 chunks). Supporting multi-PDF user uploads would warrant moving to Postgres `pgvector` and per-collection filtering.
- **Synchronous Responses:** `POST /ask` returns single-turn JSON per the evaluation contract; streaming SSE responses would improve perceived latency for interactive chat.
- **Process-Local Rate Limiter:** The in-memory `_SlidingWindowLimiter` assumes a single Uvicorn worker; multi-worker deployments would need Redis-backed rate limiting.
