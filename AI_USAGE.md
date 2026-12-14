# AI Usage & Engineering Reflection

I used **Antigravity** (an AI coding agent) along with Google Gemini APIs (`gemini-3.5-flash-lite` and `gemini-embedding-001`) to build this project. Since this is an internship submission, I want to be completely honest about how I used AI, what I changed myself, and what mistakes we caught along the way.

---

## 1. Which AI Tools I Used & What For
- **Antigravity (AI Coding Agent):** Helped me write the FastAPI backend, data schemas, PDF extraction code, search index (`FAISS` + `BM25`), the web UI (`HTML/CSS/JS`), and the `pytest` test suite.
- **Google Gemini APIs (`gemini-3.5-flash-lite` & `gemini-embedding-001`):** Used once during setup to read and describe the 18 cropped figure images into `data/processed/figures.json`, and at runtime to embed user questions and generate grounded answers.

---

## 2. What the AI Mostly Wrote vs. What I Changed Myself
- **Mostly AI-written:** The FastAPI endpoint setup, error handlers, rate limiter, frontend CSS/JavaScript, and unit test boilerplate.
- **What I drove and changed myself:**
  - I opened `Machine_Learning_Essentials.pdf` and tested extraction early, which showed three real problems: 15 borderless tables that normal PDF libraries couldn't read, 18 vector figures drawn directly on the page, and printed page numbers that are off by 4 from the actual PDF pages.
  - I checked that `POST /ask` returns the exact 2-key `{answer, sources}` format, added a minimum match cutoff so out-of-book questions reply `"I don't know"`, made sure cited page numbers come from retrieved chunks, and restricted `/api/assets/` to PNG files inside `data/processed/`.
  - I ran the 41 offline tests, the 24-question live evaluation, and checked the web UI myself in desktop and mobile views instead of assuming the code worked.

---

## 3. One AI Idea I Did Not Accept, and Why
- **The Idea:** Early on, the AI suggested using `pdfplumber` / PyMuPDF's default table finder, plus a bigger stack with Postgres `pgvector` and a React frontend.
- **Why I Said No:** When I tested the default table finders on this PDF, they grabbed a chart legend instead of `Table 3.5.1` and returned nothing for `Table A.1.1`. Also, Postgres and React would have made the project harder to run and grade. Keeping it to a custom coordinate-based table reader, local `FAISS` + `BM25`, and plain `HTML/CSS/JS` made the app much simpler and easier to run with one command.

---

## 4. One Mistake the AI Made, and How I Found It
- **Mistake 1 (Wrong Gemini Model Name):** The AI initially put `gemini-2.5-flash` in `src/config.py`. When I ran a live API test, it failed with a `404` error because that model wasn't available on the endpoint. I updated `src/config.py` to `gemini-3.5-flash-lite` and re-tested the figure descriptions and live `/ask` calls.
- **Mistake 2 (Evaluation Scorer Shortcut):** While reviewing `tools/evaluate.py`, I noticed that a math question could pass if the answer text happened to contain the right number, even if the Python calculator didn't run. I updated the scorer so calculation questions only pass when the Python AST calculator actually computes the right result, and added a test in `tests/test_evaluate.py` to lock that in.

---

## What I Learned
Building this with an AI agent showed me that **checking the data and testing edge cases is the real job**. Looking at what the PDF extractor actually pulled out, testing error cases (`400`, `422`, `503`, and `"I don't know"`), and reporting honest results (`22/24 = 91.7%` in `TEST_REPORT.md`) mattered much more than writing code quickly.
