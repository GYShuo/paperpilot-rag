from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

from paper_rag.api.main import QA_ERROR_HEADER, AskResponse
from paper_rag.evaluation.pdf_qa_evaluator import (
    EvidencePassage,
    Suite,
    check_answer,
    run_case,
    run_pending_cases,
    summarize,
    validate_references,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def suite():
    source = ROOT / "data/benchmarks/pdf_qa_zh_v1.json"
    return Suite.model_validate_json(source.read_bytes())


def test_reference_excerpts_match_bundled_pdfs(suite):
    validate_references(suite, ROOT / "paper_pdf")


def test_study_scope_references_match_bundled_pdfs():
    source = ROOT / "data/benchmarks/pdf_qa_zh_study_scope_v1.json"
    validate_references(
        Suite.model_validate_json(source.read_bytes()), ROOT / "paper_pdf"
    )


def mock_comparison_response(case, suite):
    statements = ["第一篇共有28人，男女比14:14。", "第二篇共有28人，男女比19:9。"]
    return {
        "answerable": True,
        "answer": "\n".join(statements),
        "claims": [
            {
                "text": text,
                "citations": [{"evidence_id": f"E{index}", "quote": item.quote}],
            }
            for index, (text, item) in enumerate(
                zip(statements, case.evidence, strict=True), start=1
            )
        ],
        "citations": [
            {
                "evidence_id": f"E{index}",
                "paper_id": suite.papers[item.paper].paper_id,
                "paper_title": item.paper,
                "page": f"Page {item.page}",
                "page_number": item.page,
                "source_url": (
                    f"http://testserver/papers/{suite.papers[item.paper].paper_id}"
                    f"/pdf#page={item.page}"
                ),
                "text": item.quote,
            }
            for index, item in enumerate(case.evidence, start=1)
        ],
    }


@pytest.mark.parametrize("mismatch", [None, "fact", "excerpts", "link"])
def test_comparison_checks_facts_excerpts_and_links(suite, mismatch):
    case = next(case for case in suite.cases if case.id == "compare-demographics")
    answer = mock_comparison_response(case, suite)
    expected = "pass"
    failed_checks = set()
    if mismatch == "fact":
        answer["answer"] = answer["answer"].replace("19:9", "20:8")
        answer["claims"][1]["text"] = answer["claims"][1]["text"].replace(
            "19:9", "20:8"
        )
        expected, failed_checks = "check_failed", {"key_facts", "paper_attribution"}
    elif mismatch == "excerpts":
        wrong_quote = "We needed a sample size of 28 participants."
        answer["citations"][1]["text"] = wrong_quote
        answer["claims"][1]["citations"][0]["quote"] = wrong_quote
        expected, failed_checks = (
            "check_failed",
            {"reference_excerpts", "paper_attribution"},
        )
    elif mismatch == "link":
        answer["citations"][1]["source_url"] = answer["citations"][1][
            "source_url"
        ].replace("#page=7", "#page=8")
        expected, failed_checks = "check_failed", {"pdf_links"}

    with httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)),
    ) as client:
        result = run_case(client, case, suite.papers)

    assert result["outcome"] == expected
    assert {
        name for name, passed in result["checks"].items() if not passed
    } == failed_checks


@pytest.mark.parametrize(
    "mismatch", ["swapped_values", "swapped_sources", "merged_claim"]
)
def test_attribution_rejects_correct_numbers_bound_to_the_wrong_paper(suite, mismatch):
    case = next(case for case in suite.cases if case.id == "compare-demographics")
    answer = mock_comparison_response(case, suite)
    first, second = answer["claims"]
    if mismatch == "swapped_values":
        first["text"] = first["text"].replace("14:14", "19:9")
        second["text"] = second["text"].replace("19:9", "14:14")
    elif mismatch == "swapped_sources":
        first["citations"], second["citations"] = (
            second["citations"],
            first["citations"],
        )
    else:
        first["text"] += second["text"]
        first["citations"] += second["citations"]
        answer["claims"] = [first]
    answer["answer"] = "\n".join(claim["text"] for claim in answer["claims"])

    checks = check_answer(case, suite.papers, AskResponse.model_validate(answer))

    assert checks["key_facts"]
    assert checks["reference_excerpts"]
    assert checks["claim_excerpts"]
    assert not checks["paper_attribution"]


def test_each_paper_can_use_an_equivalent_reference_passage(suite):
    original = next(case for case in suite.cases if case.id == "compare-demographics")
    first, second = original.evidence
    alternative = EvidencePassage(
        page=2, quote="Participants included 14 women and 14 men."
    )
    first = first.model_copy(update={"alternatives": [alternative]})
    case = original.model_copy(update={"evidence": [first, second]})
    payload = mock_comparison_response(case, suite)
    payload["citations"][0].update(page_number=2, text=alternative.quote)

    assert check_answer(case, suite.papers, AskResponse.model_validate(payload))[
        "reference_excerpts"
    ]

    payload["citations"][1]["text"] = alternative.quote
    assert not check_answer(case, suite.papers, AskResponse.model_validate(payload))[
        "reference_excerpts"
    ]


@pytest.mark.parametrize("out_of_scope", [False, True])
def test_case_exclusions_catch_an_added_unsupported_scope(suite, out_of_scope):
    original = next(case for case in suite.cases if case.id == "compare-demographics")
    case = original.model_copy(
        update={"forbidden_answer_patterns": [r"真人实验共有\s*40\s*人"]}
    )
    payload = mock_comparison_response(case, suite)
    if out_of_scope:
        payload["claims"][0]["text"] += "真人实验共有 40 人。"
        payload["answer"] = "\n".join(claim["text"] for claim in payload["claims"])

    checks = check_answer(case, suite.papers, AskResponse.model_validate(payload))

    assert checks["key_facts"]
    assert checks["reference_excerpts"]
    assert checks["answer_scope"] is not out_of_scope


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("第一篇长和宽均为100米，第二篇长宽各40米。", True),
        ("第一篇长和宽均为100米，第二篇长40米、宽60米。", False),
    ],
)
def test_virtual_space_accepts_equivalent_square_size_wording(suite, answer, expected):
    case = next(case for case in suite.cases if case.id == "compare-virtual-space")
    payload = mock_comparison_response(case, suite)
    payload["answer"] = answer

    checks = check_answer(case, suite.papers, AskResponse.model_validate(payload))

    assert checks["key_facts"] is expected


def test_provider_errors_do_not_count_as_incorrect_abstentions(suite):
    case = next(case for case in suite.cases if case.id == "missing-log-digest")
    responses = iter(
        [
            httpx.Response(
                200,
                json={"answerable": False, "answer": "unanswerable", "citations": []},
            ),
            httpx.Response(
                429,
                headers={QA_ERROR_HEADER: "model_rate_limited", "Retry-After": "15"},
            ),
        ]
    )
    with httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(lambda request: next(responses)),
    ) as client:
        results = [run_case(client, case, suite.papers) for _ in range(2)]

    summary = summarize(results)
    assert summary["total"] == 2
    assert summary["pass"] == summary["request_error"] == 1
    assert summary["check_failed"] == 0
    assert summary["checks"]["answerability"] == {"passed": 1, "total": 1}
    assert summary["request_errors_by_code"] == {"model_rate_limited": 1}
    assert results[1]["retry_after"] == "15"


def test_in_process_server_error_is_recorded(suite):
    app = FastAPI()

    @app.post("/ask")
    def ask():
        return Response(status_code=502)

    with TestClient(app) as client:
        result = run_case(client, suite.cases[0], suite.papers)

    assert result["outcome"] == "request_error"
    assert result["http_status"] == 502
    assert result["error_code"] == "http_502"
    assert "checks" not in result


@pytest.mark.parametrize("retry_after", ["45", None, "invalid"])
def test_pending_cases_skip_completed_and_stop_at_rate_limit(suite, retry_after):
    completed, limited, later = suite.cases[:3]
    requests = []

    def rate_limit(request):
        requests.append(request)
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        return httpx.Response(429, headers=headers)

    with httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(rate_limit)
    ) as client:
        updates = list(
            run_pending_cases(
                client, [completed, limited, later], suite.papers, {completed.id}, 0
            )
        )
    assert len(requests) == len(updates) == 1
    result, pause_until = updates[0]
    assert result["id"] == limited.id
    assert result["error_code"] == "http_429"
    assert (pause_until is not None) == (retry_after == "45")
