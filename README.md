![ml-essentials-pdf-rag banner](assets/banner.jpg)

# Machine Learning Essentials — Grounded PDF RAG Chatbot

A Python + FastAPI Retrieval-Augmented Generation (RAG) service and interactive **Split Study Desk** playground built to answer questions strictly from `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + Appendix A) with verified PDF page citations, cropped figure/table evidence, and deterministic Python arithmetic.

---

## Key Features

- **Booktabs LaTeX Table Extraction (`15/15` tables):** Reconstructs borderless LaTeX booktabs tables using horizontal vector rules and word `(x0, y0, x1, y1)` column gutters into intact Markdown tables, row summaries, and 200-DPI PNG crops.
- **Pre-Computed Vision Figure Cache (`18/18` figures):** All 18 vector-drawn figures are cropped at 200 DPI and transcribed into committed [`data/processed/figures.json`](data/processed/figures.json) and `data/processed/figures/*.png`, so evaluators can run the app without running vision extraction.
- **Structure-Aware Atomic Chunking (`213` chunks):** Never splits tables, figures, formulas, or worked examples across chunk boundaries; maps every chunk to its canonical TOC section and 1-based PDF page (`1..48`).
- **Hybrid Retrieval (FAISS + BM25 + RRF):** Combines `gemini-embedding-001` dense cosine similarity (`FAISS IndexFlatIP`) with `BM25Okapi` lexical matching via Reciprocal Rank Fusion (`k = 60`), preserving dotted labels (`Table A.1.1`, `Figure 7.1.1`).
- **Sandboxed Python AST Calculator:** Numerical questions are evaluated deterministically using `ast.parse(..., mode="eval")` (never `eval()` or `exec()`), returning exact computed steps rather than relying on LLM mental math.
- **Strict Grounding & Honest Refusal:** Dual retrieval confidence floor, post-generation citation verification, and automatic `"I don't know"` + `sources: []` enforcement for out-of-book topics.
- **Split Study Desk Web Playground (`GET /`):** Side-by-side answer and sticky Source Folio viewer displaying exact 200-DPI figure/table PNGs, Python calculation steps, telemetry, and a collapsible `Inspect POST /ask JSON` drawer.

---

## Main Choices (Tables, Figures & Maths)

- **Tables (Coordinate-Based Booktabs Extraction):** `Machine_Learning_Essentials.pdf` uses borderless LaTeX `booktabs` tables (horizontal rules only, zero vertical borders). Because standard table extractors (`pdfplumber`, `fitz.find_tables()`) misparsed plot legends or returned empty rows, `src/ingest/pdf_extractor.py` locates the three horizontal vector rules below each `Table X.Y.Z.` caption and splits columns by horizontal whitespace gutters, preserving all 15 tables intact as Markdown, row summaries, and 200-DPI PNGs.
- **How Figures Are Made Searchable:** All 18 vector-drawn figures are cropped at 200 DPI and transcribed offline via `gemini-3.5-flash-lite` Vision into [`data/processed/figures.json`](data/processed/figures.json) alongside their captions, section titles, and 1-based PDF page numbers. During chunking, each figure becomes an atomic `ChunkRecord` indexed in both `FAISS` and `BM25Okapi`, so evaluators can run the app without needing a vision model at runtime.
- **Maths (Sandboxed Python AST Evaluator):** Instead of trusting LLM mental arithmetic, the grounded QA prompt extracts a pure numeric `math_expression`, which `src/math_eval.py` evaluates deterministically using `ast.parse(..., mode="eval")` (never `eval()` or `exec()`) with strict node and exponent caps before synthesizing the final answer.
- **Page Numbering (`-4` Offset):** Printed footer page numbers lag PDF page indices by 4 (e.g., PDF p. 47 prints `43`). All citations strictly use 1-based PDF page numbers (`1..48`).

---

## Architecture

![System Architecture](assets/architecture.svg)

See [ARCHITECTURE.md](ARCHITECTURE.md) for details on booktabs extraction, hybrid FAISS + BM25 RRF retrieval, and the Python AST math sandbox.

---

## What Does Not Work Well Yet

- **Multi-Page Section Citations:** When a concept spans two pages (e.g., `3.3 Flexibility, Underfitting and Overfitting` across pp. 16–17), the retriever may cite the page where the definition begins (p. 16) rather than the discussion page (p. 17).
- **LLM Rounding in `math_expression`:** Because `round(...)` is in the math whitelist, the model occasionally mimics the textbook's whole-number rounding (e.g., `16.0%` instead of `16.1%` in `calc_03`) unless exact decimals are requested.
- **Single-Book & Single-Turn Scope:** The local `FAISS` + `BM25` index is tailored to this 48-page textbook and single-turn `POST /ask` JSON; streaming SSE responses, persistent multi-turn chat history, and multi-PDF uploads are not implemented yet.

---

## Prerequisites

- Python `>= 3.11` (developed on `3.12`) and [`uv`](https://docs.astral.sh/uv/)
- A Google Gemini API key (`GEMINI_API_KEY`) for runtime embeddings (`gemini-embedding-001`) and grounded generation (`gemini-3.5-flash-lite`)
- *(Optional)* Docker & Docker Compose for containerized runs

---

## Quickstart (Local)

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=your_key_here
   ```

3. **Start the FastAPI server:**
   ```bash
   uv run uvicorn src.main:app --host 127.0.0.1 --port 8000
   ```
   Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the Split Study Desk UI.

*(Optional)* To rebuild the figure vision cache or FAISS index from scratch:
```bash
uv run python -m tools.build_index --rebuild-index
```

---

## Quickstart (Docker)

```bash
cp .env.example .env
# Add GEMINI_API_KEY to .env
docker compose up --build
```
The service exposes port `8000` and includes a `/healthz` container healthcheck.

---

## API Reference

### `POST /ask` (Evaluation Contract)
Returns an exact 2-key JSON payload (`answer`, `sources`) plus non-invasive telemetry headers (`X-Request-ID`, `X-Latency-Ms`, `X-LLM-Calls`, `X-Prompt-Tokens`, `X-Completion-Tokens`).

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

```json
{
  "answer": "According to Table A.1.1, k-nearest neighbours and kernel SVM are slow to scale to big data.",
  "sources": [
    {
      "section": "A.1 Algorithm Selection Guide",
      "page": 47,
      "type": "table",
      "label": "Table A.1.1"
    }
  ]
}
```

### Other Endpoints
- `POST /api/ask-detail` — Extended payload used by the Study Desk UI (`answer`, `sources`, `telemetry`, `evidence_cards`).
- `GET /api/assets/{category}/{filename}` — Serves cropped 200-DPI `figures/*.png` or `tables/*.png` assets with strict path-traversal containment.
- `GET /healthz` — Readiness probe returning `200 OK` (or `503` if PDF/index is missing) with chunk, table, and figure counts.
- `GET /` — Split Study Desk web playground.

---

## Testing & Evaluation

```bash
# Lint + offline test suite (41 tests, zero external API calls)
uv run ruff check . && uv run pytest -m "not live_api"

# Run the 24-question live evaluation harness (rate-paced for Gemini Free Tier)
uv run python -m tools.evaluate --delay-s 4.5 --output .tmp/eval_results.json
```

---

## Project Structure

```plaintext
├── data/
│   ├── raw/Machine_Learning_Essentials.pdf   # 48-page source textbook
│   ├── processed/                            # Committed figures.json + 33 PNG crops (15 tables, 18 figures)
│   └── index/                                # Pre-built FAISS index, chunks.json, manifest.json
├── src/
│   ├── config.py                             # Pydantic settings & PDF path resolution
│   ├── schemas.py                            # API, ingestion, chunk, and math contracts
│   ├── math_eval.py                          # Sandboxed Python AST arithmetic evaluator
│   ├── main.py                               # FastAPI server, rate limiter, error handlers, static mount
│   ├── ingest/
│   │   ├── pdf_extractor.py                  # PyMuPDF booktabs table & vector figure extractor
│   │   └── chunker.py                        # Structure-aware atomic chunker
│   ├── llm/gemini_client.py                  # google-genai client with retries & LRU query cache
│   ├── retrieval/hybrid_store.py             # FAISS + BM25Okapi store with RRF fusion
│   ├── qa/pipeline.py                        # Grounded QA pipeline, math dispatch & refusal guards
│   └── static/                               # Split Study Desk UI (HTML/CSS/JS)
├── tools/
│   ├── build_index.py                        # Offline vision transcription & index builder CLI
│   ├── evaluate.py                           # 24-question automated evaluation harness
│   └── verify_connections.py                 # Local PDF, FAISS/BM25, and Gemini connectivity check
├── tests/                                    # Offline pytest suite + 24-question eval dataset
├── Dockerfile & docker-compose.yml           # Non-root container setup
└── .github/workflows/ci.yml                  # Automated ruff + offline pytest CI
```
