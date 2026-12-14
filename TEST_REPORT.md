# Test & Evaluation Report

## 1. Automated Offline Test Suite

Executed via `uv run ruff check . && uv run pytest -m "not live_api"` (zero external network or Gemini API calls; uses real `PyMuPDF`, `HybridStore`, `FastAPI TestClient`, and edge fakes only for Gemini calls):

| Test Module | Count | Coverage | Status |
|---|---|---|---|
| `tests/test_pdf_extractor.py` | 3 | 48-page extraction, all 15 booktabs tables, all 18 figures, `-4` page offset | Pass |
| `tests/test_chunker.py` | 2 | Atomic table/figure/worked-example preservation, deterministic `chunk_id`s | Pass |
| `tests/test_math_eval.py` | 14 | AST arithmetic, whitelisted functions, complex-power & injection blocking | Pass |
| `tests/test_hybrid_store.py` | 3 | FAISS+BM25 RRF ranking, dotted label matching, manifest integrity checks | Pass |
| `tests/test_qa_pipeline.py` | 4 | Confidence floor refusal, citation filtering, Python AST math dispatch | Pass |
| `tests/test_api.py` | 11 | `/ask` 2-key contract, telemetry headers, `400`/`422`/`429`/`503` errors, asset traversal, `/` UI | Pass |
| `tests/test_evaluate.py` | 4 | 24-question dataset validation, strict calculation & refusal scoring rules | Pass |
| **Total** | **41** | **Lint (`ruff check .`): 0 errors** | **41/41 Pass** |

---

## 2. Live 24-Question Evaluation Summary

Executed via `uv run python -m tools.evaluate --delay-s 4.5 --output .tmp/eval_results.json` against the pre-built index (`213` chunks) and `gemini-3.5-flash-lite` + `gemini-embedding-001`:

- **Overall Accuracy:** **22 / 24 (91.7%)**
- **Average Latency:** **3,407.3 ms**

| Category | Passed | Total | Accuracy |
|---|---:|---:|---:|
| `table` | 5 | 5 | **100.0%** |
| `figure` | 5 | 5 | **100.0%** |
| `calculation` | 5 | 5 | **100.0%** |
| `not_in_book` | 4 | 4 | **100.0%** |
| `text` | 3 | 5 | **60.0%** |

---

## 3. Complete 24-Question Evaluation Results

### Text & Conceptual Questions (3/5 Pass)
| ID | Question | Result | Cited Sources | Latency | Notes |
|---|---|---|---|---:|---|
| `text_01` | What is the difference between underfitting and overfitting? | **FAIL** | PDF p. 16 (`Definition 3.3.1`, prose) | 5,713 ms | Correct explanation; harness expected PDF p. 17 while `Definition 3.3.1` starts on p. 16. |
| `text_02` | Why should the test set only be used once after all tuning is complete? | **PASS** | PDF p. 24 (`Definition 5.1.1`), p. 8 (`Figure 1.5.1`) | 1,621 ms | Grounded explanation of keeping the test set untouched until tuning completes. |
| `text_03` | Does Ridge regression shrink unimportant feature weights to exactly zero? | **FAIL** | PDF p. 18 (`Table 3.5.1`), p. 17 (prose) | 2,248 ms | Answered accurately ("No... shrinks all weights smoothly towards zero"); missed rigid harness keyword `near zero`/`lasso`. |
| `text_04` | Why can high classification accuracy be misleading on imbalanced datasets? | **PASS** | PDF p. 26 (`Worked Example: Why accuracy can mislead`), p. 25 | 2,470 ms | Explained majority-class bias when a useless model never flags rare positives. |
| `text_05` | What is the main difference between generative and discriminative classifiers? | **PASS** | PDF p. 22 (prose, `Table 4.4.1`) | 1,384 ms | Contrasted modeling class data generation vs. direct decision boundaries. |

### Booktabs Table Questions (5/5 Pass)
| ID | Question | Result | Cited Sources | Latency | Notes |
|---|---|---|---|---:|---|
| `table_01` | Which algorithms are slow to scale to big data? | **PASS** | PDF p. 47 (`Table A.1.1`) | 1,746 ms | Identified `k-nearest neighbours` and `kernel SVM`. |
| `table_02` | According to Table 3.5.1, which regression method sets weights exactly to zero and what penalty does it use? | **PASS** | PDF p. 18 (`Table 3.5.1`) | 2,491 ms | Identified `Lasso` and `sum of absolute values` penalty. |
| `table_03` | In Table 5.3.1, what is the entry when the actual class is Positive and the prediction is Negative? | **PASS** | PDF p. 25 (`Table 5.3.1`) | 1,626 ms | Identified `False negative (FN)`. |
| `table_04` | According to Table 7.2.1, what does bagging mainly reduce compared to gradient boosting? | **PASS** | PDF p. 35 (`Table 7.2.1`) | 1,244 ms | Bagging reduces `variance`; gradient boosting reduces `bias`. |
| `table_05` | According to Table 8.2.1, what is the output range and typical role of ReLU? | **PASS** | PDF p. 40 (`Table 8.2.1`) | 1,448 ms | Output range `0 upwards`; default for `hidden layers`. |

### Vector Figure Questions (5/5 Pass)
| ID | Question | Result | Cited Sources | Latency | Notes |
|---|---|---|---|---:|---|
| `figure_01` | According to Figure 7.1.1, should a loan applicant with income 55k and debt ratio 0.60 be approved or rejected? | **PASS** | PDF p. 33 (`Figure 7.1.1`) | 1,773 ms | Correctly traversed `Income > 40k -> Debt ratio > 0.45 -> Reject`. |
| `figure_02` | According to Figure 7.1.1, should a loan applicant with income 30k who has a guarantor be approved or rejected? | **PASS** | PDF p. 33 (`Figure 7.1.1`) | 5,886 ms | Correctly traversed `Income <= 40k -> Has guarantor: yes -> Approve`. |
| `figure_03` | What is the first step in the iterative machine learning workflow shown in Figure 1.5.1? | **PASS** | PDF p. 8 (`Figure 1.5.1`) | 2,015 ms | Identified `Define problem`. |
| `figure_04` | Which four activation functions are plotted in Figure 8.2.1? | **PASS** | PDF p. 39 (`Figure 8.2.1`) | 1,659 ms | Listed `Sigmoid`, `tanh`, `ReLU`, and `Leaky ReLU`. |
| `figure_05` | In Figure 9.1.1, after which iteration rounds are the k-means centroids shown? | **PASS** | PDF p. 43 (`Figure 9.1.1`) | 2,446 ms | Identified rounds `1`, `2`, and `10`. |

### Calculation Questions via Python AST (5/5 Pass)
| ID | Question | Result | Python AST Result | Cited Sources | Latency |
|---|---|---|---:|---|---:|
| `calc_01` | House-price model (Section 3.2): 70 m², 5 years old | **PASS** | `179.5` | PDF p. 16 (`Worked Example: Reading a fitted model`), p. 19 | 5,831 ms |
| `calc_02` | House-price model (Section 3.2): 120 m², 10 years old | **PASS** | `277.0` | PDF p. 16 (`Worked Example: Reading a fitted model`) | 3,079 ms |
| `calc_03` | Medical test (Section 2.2): 95 true positives out of 590 positive results (%) | **PASS** | `16.0` | PDF p. 11 (`Worked Example: A medical test`) | 2,483 ms |
| `calc_04` | Fraud detector (Section 5.3): 80 true positives out of 120 alarms (precision %) | **PASS** | `67.0` | PDF p. 26 (`Worked Example: Why accuracy can mislead`) | 3,498 ms |
| `calc_05` | Fraud detector (Section 5.3): 10,000 tx, 100 frauds, 80 caught, 40 FP (accuracy %) | **PASS** | `99.4` | PDF p. 26 (`Worked Example: Why accuracy can mislead`) | 14,825 ms |

### Out-of-Book Refusal Questions (4/4 Pass)
| ID | Question | Result | Cited Sources | Latency | Notes |
|---|---|---|---|---:|---|
| `oob_01` | How does multi-head self-attention work in Transformer models? | **PASS** | `[]` | 5,349 ms | Returned `"I don't know. That topic is not covered in Machine Learning Essentials."` |
| `oob_02` | How does LoRA (Low-Rank Adaptation) fine-tune large language models? | **PASS** | `[]` | 1,755 ms | Refused cleanly with `sources: []`. |
| `oob_03` | Explain message passing in Graph Neural Networks (GNNs). | **PASS** | `[]` | 4,955 ms | Refused cleanly with `sources: []`. |
| `oob_04` | What is the clipped surrogate objective in Proximal Policy Optimization (PPO)? | **PASS** | `[]` | 4,230 ms | Refused cleanly with `sources: []`. |

---

## 4. Three Documented Mistakes & Root Causes

1. **Mistake 1 — Standard PDF Table Extractors Failed on Booktabs Tables**
   - *Symptom:* Early extraction checks using `pdfplumber.extract_tables()` and PyMuPDF `find_tables()` misparsed a plot legend on PDF p. 18 as `Table 3.5.1` and returned `[]` for `Table A.1.1` on PDF p. 47.
   - *Root Cause:* `Machine_Learning_Essentials.pdf` uses LaTeX `booktabs` styling (only horizontal top/mid/bottom rules, zero vertical borders). Line-grid table detectors expect vertical cell borders.
   - *Fix:* Built a custom coordinate-based extractor in `src/ingest/pdf_extractor.py` that matches `^Table\s+([A-Z0-9]+\.[0-9]+\.[0-9]+)\.\s+`, finds the 3 horizontal rules below the caption, and splits columns by horizontal whitespace gutters. Verified all `15/15` tables extract intact.

2. **Mistake 2 — Printed Page Numbers vs. PDF Page Numbers (`-4` Offset)**
   - *Symptom:* Initial page-number checks noticed `Table A.1.1` prints page `43` in the footer while PyMuPDF reports page `47` (due to 4 front-matter pages).
   - *Root Cause:* Relying on printed footer text or naive regex page parsing shifts every citation by 4 pages.
   - *Fix:* Standardized the entire pipeline (`src/schemas.py`, `pdf_extractor.py`, `chunker.py`, UI Source Folio) on **1-based PDF page indices (`1..48`)** and added explicit test assertions verifying `Table A.1.1` = PDF p. `47` and `Figure 7.1.1` = PDF p. `33`.

3. **Mistake 3 — Multi-Page Section Boundaries & LLM Rounding in `math_expression`**
   - *Symptom:* In the live 24-question run, `text_01` cited PDF p. `16` (`Definition 3.3.1`) while the ground-truth expected p. `17`, and `text_03` answered accurately ("shrinks all weights smoothly towards zero") without matching the strict keyword list. Additionally, on `calc_03` and `calc_04`, the LLM emitted `round((95 / 590) * 100)` (`16.0` instead of `16.1`) and `round((80 / 120) * 100)` (`67.0` instead of `66.67`) because the textbook's worked examples round to whole percentages.
   - *Root Cause:* Sections span multiple pages (e.g., `3.3` spans pp. 16–17), and the LLM mimicked the textbook's integer rounding inside `math_expression` when `round(...)` was available in the AST whitelist.
   - *Takeaway:* Rather than loosening test assertions to hide these behaviors, both findings are documented here; in a future iteration, `eval_questions.json` can accept section-range page lists `[16, 17]` and the `SYSTEM_PROMPT` can instruct the model to avoid `round()` inside `math_expression` unless explicitly asked to round.
