# AI Usage & Engineering Reflection

I used **Antigravity** (an AI coding agent) alongside Google Gemini APIs (`gemini-3.5-flash-lite` and `gemini-embedding-001`) to build this project. Because this is an internship submission, I want to be completely transparent about where AI accelerated my work and where my own engineering judgment, debugging, and verification were essential.

---

## How AI Was Used

### 1. Code Scaffolding & Boilerplate
- Antigravity helped scaffold the FastAPI routes (`src/main.py`), Pydantic v2 data contracts (`src/schemas.py`), the `google-genai` client wrapper with exponential backoff (`src/llm/gemini_client.py`), and the Split Study Desk frontend (`src/static/index.html`, `styles.css`, `app.js`).
- It also helped write unit and integration test suites (`tests/test_*.py`) following a test-first workflow, ensuring every module had deterministic offline coverage before moving on.

### 2. Offline Vision Transcription
- During index preparation (`tools/build_index.py`), `gemini-3.5-flash-lite` Vision transcribed all 18 cropped 200-DPI figure PNGs into structured JSON (`data/processed/figures.json`). Committing this cache lets reviewers run the chatbot without needing to re-run Vision extraction.

---

## Where Human Engineering Judgment Mattered

AI coding agents are fast at generating plausible code, but they will miss subtle real-world data quirks unless you inspect the inputs and verify outputs empirically. Key interventions I made or enforced:

1. **Inspecting the PDF Before Writing Code:**
   - Before building the ingestion pipeline, I ran an exploratory inspection on `Machine_Learning_Essentials.pdf`. That immediately exposed three traps: (a) 15 borderless LaTeX booktabs tables that broke standard `pdfplumber`/`fitz.find_tables()` calls, (b) 18 vector-drawn figures with floating axis text, and (c) a `-4` offset between printed footer page numbers and actual PDF page numbers. Designing the coordinate-gutter extractor around those real observations prevented silent data corruption.

2. **Model Deprecation & Live Connectivity Checks:**
   - My initial configuration targeted `gemini-2.5-flash`, which returned a `404` when tested against the live Gemini API. Running a dedicated connectivity check caught this early, allowing me to update `src/config.py` to `gemini-3.5-flash-lite` with a clean fallback validator.

3. **Security & Determinism Over LLM Trust:**
   - I refused to let the LLM perform mental arithmetic or execute arbitrary strings via `eval()`. Instead, `src/math_eval.py` parses `math_expression` with `ast.parse(..., mode="eval")` under strict node-count and exponent caps.
   - Similarly, I enforced a dual retrieval confidence floor, post-generation citation ID filtering (so the LLM cannot invent page numbers), and `Path.is_relative_to()` path-traversal checks on `/api/assets/`.

4. **Independent Diff & UI Review:**
   - After implementing the web UI and evaluation harness, I ran structured code reviews and browser checks (`1280x800` desktop and `390x844` mobile). Those checks caught real bugs that unit tests missed: a vertical layout shift on the loading progress bar, an async race condition when clicking `Clear` or preset chips mid-request, and an evaluation scorer edge case where numeric questions could pass without verifying `python_calculation`.

5. **Honest Evaluation Reporting:**
   - When the 24-question live evaluation scored `22/24 (91.7%)`, I kept the two `text` misses (`text_01` and `text_03`) intact in `TEST_REPORT.md` instead of weakening the test assertions to manufacture a `100%` score.

---

## What I Learned
Working with an AI agent as a junior/intern engineer taught me that **verification is the real bottleneck, not typing code**. Defining exact API contracts (`POST /ask` 2-key JSON), inspecting actual data artifacts (like `Table A.1.1` Markdown and `Figure 7.1.1` transcriptions), and testing failure paths (`400`, `422`, `429`, `503`, and out-of-book refusals) are what turn an AI-assisted prototype into reliable software.
