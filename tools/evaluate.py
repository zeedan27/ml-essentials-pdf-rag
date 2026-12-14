"""Automated 24-question evaluation harness for the Machine Learning Essentials RAG API."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

import httpx
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from src.main import create_app
from src.schemas import AskDetailResponse

EvalCategory = Literal["text", "table", "figure", "calculation", "not_in_book"]
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


class EvalQuestion(BaseModel):
    """Single ground-truth evaluation item."""

    id: str
    category: EvalCategory
    question: str
    expected_any_groups: list[list[str]] = Field(default_factory=list)
    expected_page: int | None = None
    expected_label: str | None = None
    expected_number: float | None = None
    number_tolerance: float | None = None


class EvalResult(BaseModel):
    """Scored outcome for a single evaluation question."""

    id: str
    category: EvalCategory
    question: str
    passed: bool
    keywords_match: bool
    page_match: bool
    label_match: bool
    number_match: bool
    answer: str
    sources: list[dict[str, object]]
    latency_ms: int
    llm_calls: int
    python_result: float | None = None
    failure_reasons: list[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    """Aggregate report written by the evaluation CLI."""

    total: int
    passed: int
    accuracy_pct: float
    avg_latency_ms: float
    by_category: dict[str, dict[str, float | int]]
    results: list[EvalResult]


def load_eval_questions(path: Path) -> list[EvalQuestion]:
    """Load and validate evaluation questions from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def _term_matches(term: str, answer_lower: str) -> bool:
    """Match term in answer, guarding pure numeric terms against version/multi-digit substrings."""
    needle = term.lower()
    if needle.isdigit():
        return re.search(rf"(?<![\d.]){re.escape(needle)}(?![\d.])", answer_lower) is not None
    return needle in answer_lower


def score_response(q: EvalQuestion, resp: AskDetailResponse) -> EvalResult:
    """Deterministically score an AskDetailResponse against ground-truth criteria."""
    answer_lower = resp.answer.strip().lower()
    reasons: list[str] = []

    if q.category == "not_in_book":
        is_refusal = answer_lower.startswith("i don't know")
        no_sources = len(resp.sources) == 0
        if not is_refusal:
            reasons.append("Missing 'I don't know' refusal prefix")
        if not no_sources:
            reasons.append(f"Expected empty sources, got {len(resp.sources)}")
        passed = is_refusal and no_sources
        return EvalResult(
            id=q.id,
            category=q.category,
            question=q.question,
            passed=passed,
            keywords_match=is_refusal,
            page_match=no_sources,
            label_match=True,
            number_match=True,
            answer=resp.answer,
            sources=[s.model_dump() for s in resp.sources],
            latency_ms=resp.telemetry.latency_ms,
            llm_calls=resp.telemetry.llm_calls,
            python_result=(
                resp.telemetry.python_calculation.result
                if resp.telemetry.python_calculation
                else None
            ),
            failure_reasons=reasons,
        )

    keywords_match = True
    for group in q.expected_any_groups:
        if not any(_term_matches(term, answer_lower) for term in group):
            keywords_match = False
            reasons.append(f"Missing any of {group}")

    page_match = True
    if q.expected_page is not None:
        page_match = any(s.page == q.expected_page for s in resp.sources)
        if not page_match:
            got_pages = [s.page for s in resp.sources]
            reasons.append(f"Expected page {q.expected_page}, got {got_pages}")

    label_match = True
    if q.expected_label is not None:
        target_label = q.expected_label.lower()
        label_match = any(s.label.lower() == target_label for s in resp.sources)
        if not label_match:
            got_labels = [s.label for s in resp.sources]
            reasons.append(f"Expected label '{q.expected_label}', got {got_labels}")

    number_match = True
    py_val = (
        resp.telemetry.python_calculation.result
        if resp.telemetry.python_calculation is not None
        else None
    )
    if q.expected_number is not None:
        tol = q.number_tolerance if q.number_tolerance is not None else 0.1
        if py_val is None:
            number_match = False
            reasons.append("Missing deterministic python_calculation result")
        else:
            number_match = abs(py_val - q.expected_number) <= tol
            if not number_match:
                reasons.append(
                    f"Expected python_calculation {q.expected_number} (±{tol}), got {py_val}"
                )

    passed = keywords_match and page_match and label_match and number_match
    return EvalResult(
        id=q.id,
        category=q.category,
        question=q.question,
        passed=passed,
        keywords_match=keywords_match,
        page_match=page_match,
        label_match=label_match,
        number_match=number_match,
        answer=resp.answer,
        sources=[s.model_dump() for s in resp.sources],
        latency_ms=resp.telemetry.latency_ms,
        llm_calls=resp.telemetry.llm_calls,
        python_result=py_val,
        failure_reasons=reasons,
    )


def _run_evaluation(
    questions: list[EvalQuestion],
    url: str | None,
    delay_s: float,
) -> EvalSummary:
    """Execute evaluation against either a live HTTP URL or in-process TestClient."""
    results: list[EvalResult] = []

    def _query_all(post_fn) -> None:
        for idx, q in enumerate(questions):
            try:
                resp_json = post_fn(q.question)
                detail = AskDetailResponse.model_validate(resp_json)
                res = score_response(q, detail)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                res = EvalResult(
                    id=q.id,
                    category=q.category,
                    question=q.question,
                    passed=False,
                    keywords_match=False,
                    page_match=False,
                    label_match=False,
                    number_match=False,
                    answer="",
                    sources=[],
                    latency_ms=0,
                    llm_calls=0,
                    python_result=None,
                    failure_reasons=[f"Request error: {exc}"],
                )
            results.append(res)
            status = "PASS" if res.passed else "FAIL"
            print(
                f"[{idx + 1}/{len(questions)}] {status} {q.id} ({q.category}) "
                f"— {res.latency_ms} ms"
            )
            if not res.passed:
                print(f"    Reasons: {', '.join(res.failure_reasons)}")
            if delay_s > 0 and idx + 1 < len(questions):
                time.sleep(delay_s)

    if url:
        base = url.rstrip("/")
        with httpx.Client(timeout=60.0) as client:
            def _http_post(question: str) -> dict[str, object]:
                r = client.post(f"{base}/api/ask-detail", json={"question": question})
                r.raise_for_status()
                return r.json()

            _query_all(_http_post)
    else:
        app = create_app(rate_limit_rpm=120)
        with TestClient(app) as client:
            def _local_post(question: str) -> dict[str, object]:
                r = client.post("/api/ask-detail", json={"question": question})
                if r.status_code != 200:
                    raise RuntimeError(f"POST /api/ask-detail failed ({r.status_code}): {r.text}")
                return r.json()

            _query_all(_local_post)

    grouped: dict[str, list[EvalResult]] = defaultdict(list)
    for res in results:
        grouped[res.category].append(res)

    by_category: dict[str, dict[str, float | int]] = {}
    for cat, items in grouped.items():
        cat_passed = sum(1 for i in items if i.passed)
        by_category[cat] = {
            "total": len(items),
            "passed": cat_passed,
            "accuracy_pct": round((cat_passed / len(items)) * 100.0, 1),
        }

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    accuracy_pct = round((passed_count / total) * 100.0, 1) if total else 0.0
    avg_latency = round(sum(r.latency_ms for r in results) / total, 1) if total else 0.0

    return EvalSummary(
        total=total,
        passed=passed_count,
        accuracy_pct=accuracy_pct,
        avg_latency_ms=avg_latency,
        by_category=by_category,
        results=results,
    )


def main() -> None:
    """CLI entrypoint for running the 24-question evaluation harness."""
    parser = argparse.ArgumentParser(description="Run grounded RAG evaluation harness.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("tests/eval_questions.json"),
        help="Path to ground-truth evaluation JSON.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional running server base URL (e.g., http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--delay-s",
        type=float,
        default=4.5,
        help="Seconds to pause between live API calls to respect free-tier RPM.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of questions (0 = all).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".tmp/eval_results.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    questions = load_eval_questions(args.questions)
    if args.limit > 0:
        questions = questions[: args.limit]

    summary = _run_evaluation(questions=questions, url=args.url, delay_s=args.delay_s)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(f"Overall: {summary.passed}/{summary.total} ({summary.accuracy_pct}%)")
    print(f"Avg Latency: {summary.avg_latency_ms} ms")
    for cat, stats in summary.by_category.items():
        print(f"  - {cat}: {stats['passed']}/{stats['total']} ({stats['accuracy_pct']}%)")
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
