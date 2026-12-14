"""Offline tests for the 24-question evaluation dataset and scoring logic."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.schemas import AskDetailResponse, MathResult, SourceItem, TelemetryInfo


def test_eval_questions_dataset_valid() -> None:
    from tools.evaluate import load_eval_questions

    questions = load_eval_questions(Path("tests/eval_questions.json"))
    assert len(questions) == 24
    ids = [q.id for q in questions]
    assert len(set(ids)) == 24

    counts = Counter(q.category for q in questions)
    assert counts == {
        "text": 5,
        "table": 5,
        "figure": 5,
        "calculation": 5,
        "not_in_book": 4,
    }
    for q in questions:
        if q.expected_page is not None:
            assert 1 <= q.expected_page <= 48


def test_score_response_in_book_pass_and_fail() -> None:
    from tools.evaluate import EvalQuestion, score_response

    q = EvalQuestion(
        id="table_01",
        category="table",
        question="Which algorithms are slow to scale to big data?",
        expected_any_groups=[["k-nearest", "k-nn"], ["kernel svm", "svm"]],
        expected_page=47,
        expected_label="Table A.1.1",
    )
    passing_resp = AskDetailResponse(
        answer="k-NN and kernel SVM are slow to scale to big data.",
        sources=[
            SourceItem(
                section="A.1 Algorithm Selection Guide",
                page=47,
                type="table",
                label="Table A.1.1",
            )
        ],
        telemetry=TelemetryInfo(
            request_id="req_1",
            latency_ms=100,
            llm_calls=1,
            prompt_tokens=100,
            completion_tokens=20,
        ),
    )
    res_pass = score_response(q, passing_resp)
    assert res_pass.passed is True
    assert res_pass.page_match is True
    assert res_pass.label_match is True

    wrong_page_resp = passing_resp.model_copy(
        update={
            "sources": [
                SourceItem(
                    section="A.1 Algorithm Selection Guide",
                    page=46,
                    type="table",
                    label="Table A.1.1",
                )
            ]
        }
    )
    res_fail = score_response(q, wrong_page_resp)
    assert res_fail.passed is False
    assert res_fail.page_match is False


def test_score_response_calculation_tolerance() -> None:
    from tools.evaluate import EvalQuestion, score_response

    q = EvalQuestion(
        id="calc_01",
        category="calculation",
        question="House price?",
        expected_any_groups=[["179.5"]],
        expected_page=16,
        expected_number=179.5,
        number_tolerance=0.1,
    )
    ok_resp = AskDetailResponse(
        answer="The predicted price is 179.5 thousand dollars.",
        sources=[
            SourceItem(section="3.2 Fitting by Least Squares", page=16, type="formula", label="")
        ],
        telemetry=TelemetryInfo(
            request_id="req_2",
            latency_ms=120,
            llm_calls=2,
            prompt_tokens=200,
            completion_tokens=30,
            python_calculation=MathResult(
                expression="40 + 2.1 * 70 - 1.5 * 5",
                result=179.5,
                formatted_steps="40 + 2.1 * 70 - 1.5 * 5 = 179.5",
            ),
        ),
    )
    assert score_response(q, ok_resp).passed is True

    bad_math_resp = ok_resp.model_copy(
        update={
            "answer": "The predicted price is 185.0 thousand dollars.",
            "telemetry": ok_resp.telemetry.model_copy(
                update={
                    "python_calculation": MathResult(
                        expression="40 + 2.1 * 70",
                        result=185.0,
                        formatted_steps="40 + 2.1 * 70 = 185.0",
                    )
                }
            ),
        }
    )
    res_bad = score_response(q, bad_math_resp)
    assert res_bad.passed is False
    assert res_bad.number_match is False

    no_calc_resp = ok_resp.model_copy(
        update={
            "telemetry": ok_resp.telemetry.model_copy(update={"python_calculation": None}),
        }
    )
    res_no_calc = score_response(q, no_calc_resp)
    assert res_no_calc.passed is False
    assert res_no_calc.number_match is False


def test_score_response_refusal_strict() -> None:
    from tools.evaluate import EvalQuestion, score_response

    q = EvalQuestion(
        id="oob_01",
        category="not_in_book",
        question="How does multi-head self-attention work?",
    )
    ok_refusal = AskDetailResponse(
        answer="I don't know. That topic is not covered in Machine Learning Essentials.",
        sources=[],
        telemetry=TelemetryInfo(
            request_id="req_3",
            latency_ms=50,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
        ),
    )
    assert score_response(q, ok_refusal).passed is True

    leaked_source = ok_refusal.model_copy(
        update={
            "sources": [
                SourceItem(section="8.1 From Neurons to Networks", page=39, type="text", label="")
            ]
        }
    )
    assert score_response(q, leaked_source).passed is False
