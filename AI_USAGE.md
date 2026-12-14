# AI Usage & Engineering Reflection

I used **Antigravity** (an AI coding agent) alongside Google Gemini APIs (`gemini-3.5-flash-lite` and `gemini-embedding-001`) to build this project. Because this is an internship submission, I want to be completely transparent about how AI was used, what I rejected or changed, and what mistakes were caught along the way.

---

## 1. Which AI Tools I Used & What For
- **Antigravity (AI Coding Agent):** Used for scaffolding the FastAPI server, Pydantic schemas, PyMuPDF coordinate-extraction helpers, hybrid FAISS + BM25 store, Split Study Desk frontend (`HTML/CSS/JS`), and offline `pytest` test suites.
- **Google Gemini APIs (`gemini-3.5-flash-lite` & `gemini-embedding-001`):** Used at index build time to transcribe the 18 cropped 200-DPI vector figures into `data/processed/figures.json`, and at runtime for dense embeddings and grounded answer generation.

---

## 2. What the AI Mostly Wrote vs. What I Changed Myself
- **Mostly AI-written:** FastAPI route boilerplate, exception handlers, rate-limiter class, Split Study Desk CSS/DOM rendering, and unit test scaffolding.
- **Human-driven & modified:**
  - I ran an empirical PDF inspection before writing ingestion code, which uncovered the 15 borderless LaTeX booktabs tables, 18 vector-drawn figures, and `-4` printed-vs-PDF page offset.
  - I enforced the exact 2-key `POST /ask` contract, the dual retrieval confidence floor, post-generation citation filtering (so the LLM cannot invent page numbers), and `Path.is_relative_to()` path-traversal protection on `/api/assets/`.
  - I required deterministic offline tests (41 tests) and live browser checks (`1280x800` desktop and `390x844` mobile) rather than relying on agent-written summaries.

---

## 3. One AI Idea I Did Not Accept, and Why
- **Rejected Idea:** Early in planning, the agent suggested using standard `pdfplumber.extract_tables()` / `fitz.find_tables()` for table extraction and a heavier multi-service stack (Postgres `pgvector` + React build pipeline).
- **Why I Rejected It:** Testing `pdfplumber` and `fitz.find_tables()` directly on `Machine_Learning_Essentials.pdf` proved they misparsed plot legends as tables (`Table 3.5.1`) and returned empty lists on `Table A.1.1`. Likewise, Postgres + React would break the simple, single-command evaluation workflow. I chose a custom coordinate-gutter booktabs extractor, local `FAISS` + `BM25`, and a zero-build vanilla HTML/CSS/JS Split Study Desk instead.

---

## 4. One Mistake the AI Made, and How I Found It
- **Mistake 1 (Retired Model Name):** The initial configuration defaulted to `gemini-2.5-flash`. When I ran the live connectivity check against the Gemini API, it failed with a `404` because that model identifier was unavailable. I switched `src/config.py` to `gemini-3.5-flash-lite` with a fallback validator and verified all 18 figure transcriptions and live QA calls against the real API.
- **Mistake 2 (Evaluation Scorer Fallback):** During a diff review of `tools/evaluate.py`, I caught that `score_response()` fell back to regex-extracted numbers in `resp.answer` even if `telemetry.python_calculation` was `None`. I tightened the scorer to require a real `python_calculation.result` on all numeric questions and added a regression test in `tests/test_evaluate.py`.

---

## What I Learned
Working with an AI coding agent as an intern candidate taught me that **verification is the real engineering work**. Inspecting raw PDF outputs, testing failure paths (`400`, `422`, `429`, `503`, and `"I don't know"` refusals), and keeping honest test results (`22/24 = 91.7%` in `TEST_REPORT.md`) matter far more than how fast code is generated.
