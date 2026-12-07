import math
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from typing import Literal
from urllib.parse import unquote, urlsplit

import httpx
from fastapi.testclient import TestClient
from httpx2 import HTTPError as TestClientHTTPError
from pydantic import BaseModel, ConfigDict, Field

from paper_rag.api.main import QA_ERROR_HEADER, AskResponse, CitationResponse
from paper_rag.data.pdf_parser import parse_paper_pdf
from paper_rag.generation.query_translation import contains_han


class Paper(BaseModel):
    filename: str
    paper_id: str


class EvidencePassage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    page: int = Field(ge=1)
    quote: str = Field(min_length=1)


class Evidence(EvidencePassage):
    paper: str
    alternatives: list[EvidencePassage] = Field(default_factory=list)
    claim_patterns: list[str] = Field(default_factory=list)

    @property
    def passages(self) -> tuple[EvidencePassage, ...]:
        return (self, *self.alternatives)


class Case(BaseModel):
    id: str
    category: Literal["single", "comparison", "unanswerable"]
    papers: list[str] = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    answer_patterns: list[str] = Field(default_factory=list)
    forbidden_answer_patterns: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class Suite(BaseModel):
    version: Literal[1]
    papers: dict[str, Paper]
    cases: list[Case] = Field(min_length=1)


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def matches_facts(text: str, patterns: list[str]) -> bool:
    text = text.replace("*", "").replace("`", "")
    return all(
        re.search(pattern, text, re.IGNORECASE | re.DOTALL) for pattern in patterns
    )


def matches_reference(
    citation: CitationResponse, evidence: Evidence, paper: Paper
) -> bool:
    return citation.paper_id == paper.paper_id and any(
        citation.page_number == passage.page
        and normalized(passage.quote) in normalized(citation.text)
        for passage in evidence.passages
    )


def has_attributed_claim(answer: AskResponse, evidence: Evidence, paper: Paper) -> bool:
    paper_citations = {
        citation.evidence_id
        for citation in answer.citations
        if citation.paper_id == paper.paper_id
    }
    reference_ids = {
        citation.evidence_id
        for citation in answer.citations
        if matches_reference(citation, evidence, paper)
    }
    for claim in answer.claims or []:
        claim_ids = {citation.evidence_id for citation in claim.citations}
        if (
            claim_ids <= paper_citations
            and claim_ids & reference_ids
            and matches_facts(claim.text, evidence.claim_patterns)
        ):
            return True
    return False


def validate_references(suite: Suite, pdf_dir: Path) -> None:
    pages = {}
    for name, paper in suite.papers.items():
        doc = parse_paper_pdf(pdf_dir / paper.filename)
        if doc.paper_id != paper.paper_id:
            raise ValueError(f"PDF fingerprint mismatch: {paper.filename}")
        pages[name] = {
            section.section_index + 1: normalized(
                " ".join(paragraph.text for paragraph in section.paragraphs)
            )
            for section in doc.sections
        }

    if len({case.id for case in suite.cases}) != len(suite.cases):
        raise ValueError("Duplicate case IDs.")
    for case in suite.cases:
        papers = set(case.papers)
        if len(papers) != len(case.papers) or not papers <= pages.keys():
            raise ValueError(f"{case.id}: invalid paper selection")
        if case.category == "unanswerable":
            if case.evidence or case.answer_patterns or case.forbidden_answer_patterns:
                raise ValueError(f"{case.id}: negative case must use abstention checks")
            continue
        if (case.category == "single") != (len(papers) == 1):
            raise ValueError(f"{case.id}: test category conflicts with paper selection")
        if not case.answer_patterns or {item.paper for item in case.evidence} != papers:
            raise ValueError(f"{case.id}: incomplete answer or evidence expectations")
        expectations = case.answer_patterns + [
            pattern for item in case.evidence for pattern in item.claim_patterns
        ]
        if not matches_facts(case.reference_answer, expectations):
            raise ValueError(
                f"{case.id}: a key-fact pattern misses its own reference answer"
            )
        if any(
            matches_facts(case.reference_answer, [pattern])
            for pattern in case.forbidden_answer_patterns
        ):
            raise ValueError(
                f"{case.id}: an exclusion matches its own reference answer"
            )
        for item in case.evidence:
            for passage in item.passages:
                if normalized(passage.quote) not in pages[item.paper].get(
                    passage.page, ""
                ):
                    raise ValueError(
                        f"{case.id}: reference excerpt missing on page {passage.page}"
                    )


def check_answer(
    case: Case, papers: dict[str, Paper], result: AskResponse
) -> dict[str, bool]:
    expected_answerable = case.category != "unanswerable"
    checks = {"answerability": result.answerable == expected_answerable}
    if not expected_answerable:
        checks["abstention_format"] = (
            result.answer == "unanswerable" and not result.citations
        )
        return checks

    answer = result.answer.replace("*", "").replace("`", "")
    citations = result.citations
    paper_ids = {papers[name].paper_id for name in case.papers}
    evidence_ids = {item.evidence_id for item in citations}
    checks["chinese_answer"] = result.answerable and contains_han(answer)
    checks["key_facts"] = result.answerable and matches_facts(
        answer, case.answer_patterns
    )
    if case.forbidden_answer_patterns:
        checks["answer_scope"] = not any(
            matches_facts(answer, [pattern])
            for pattern in case.forbidden_answer_patterns
        )
    checks["citation_contract"] = (
        bool(citations)
        and len(evidence_ids) == len(citations)
        and {item.paper_id for item in citations} == paper_ids
        and set(re.findall(r"\[(E\d+)\]", answer)) <= evidence_ids
    )
    checks["reference_excerpts"] = all(
        any(
            matches_reference(citation, item, papers[item.paper])
            for citation in citations
        )
        for item in case.evidence
    )
    checks["pdf_links"] = bool(citations) and all(
        unquote(urlsplit(item.source_url).path).endswith(f"/papers/{item.paper_id}/pdf")
        and urlsplit(item.source_url).fragment == f"page={item.page_number}"
        for item in citations
    )
    if result.claims is not None:
        chunks = {item.evidence_id: normalized(item.text) for item in citations}
        checks["claim_excerpts"] = (
            bool(result.claims)
            and result.answer == "\n".join(claim.text for claim in result.claims)
            and all(
                claim.citations
                and all(
                    normalized(item.quote)
                    and normalized(item.quote) in chunks.get(item.evidence_id, "")
                    for item in claim.citations
                )
                for claim in result.claims
            )
        )
    attributed = [item for item in case.evidence if item.claim_patterns]
    if attributed:
        checks["paper_attribution"] = all(
            has_attributed_claim(result, item, papers[item.paper])
            for item in attributed
        )
    return checks


def run_case(
    client: httpx.Client | TestClient, case: Case, papers: dict[str, Paper]
) -> dict:
    result = {
        "id": case.id,
        "category": case.category,
        "question": case.question,
        "reference_answer": case.reference_answer,
    }
    start = perf_counter()
    try:
        response = client.post(
            "/ask",
            json={
                "question": case.question,
                "paper_ids": [papers[name].paper_id for name in case.papers],
            },
        )
        result["http_status"] = response.status_code
        if timings := response.headers.get("Server-Timing"):
            result["server_timing"] = timings
        if not response.is_success:
            result["error_code"] = response.headers.get(
                QA_ERROR_HEADER, f"http_{response.status_code}"
            )
            if retry_after := response.headers.get("Retry-After"):
                result["retry_after"] = retry_after
        response.raise_for_status()
        answer = AskResponse.model_validate(response.json())
    except (httpx.HTTPError, TestClientHTTPError) as exc:
        result.update(
            outcome="request_error",
            error=str(exc).splitlines()[0],
            error_code=result.get("error_code", "transport_error"),
        )
    except ValueError as exc:
        result.update(
            outcome="request_error",
            error=str(exc).splitlines()[0],
            error_code="invalid_api_response",
        )
    else:
        checks = check_answer(case, papers, answer)
        result.update(
            outcome="pass" if all(checks.values()) else "check_failed",
            checks=checks,
            response=answer.model_dump(),
        )
    return {**result, "seconds": round(perf_counter() - start, 3)}


def retry_deadline(result: dict, now: datetime) -> datetime | None:
    if result.get("http_status") != 429 or not (value := result.get("retry_after")):
        return None
    value = value.strip()
    if value.isascii() and value.isdecimal() and len(value) <= 10:
        return now + timedelta(seconds=int(value))
    try:
        deadline = parsedate_to_datetime(value)
    except (ValueError, OverflowError):
        return None
    return deadline.astimezone(UTC) if deadline.tzinfo else None


def run_pending_cases(
    client: httpx.Client | TestClient,
    cases: list[Case],
    papers: dict[str, Paper],
    completed: set[str],
    delay_seconds: float,
) -> Iterator[tuple[dict, datetime | None]]:
    pending = (case for case in cases if case.id not in completed)
    for index, case in enumerate(pending):
        if index and delay_seconds:
            sleep(delay_seconds)
        result = run_case(client, case, papers)
        pause_until = retry_deadline(result, datetime.now(UTC))
        yield result, pause_until
        if result.get("http_status") == 429:
            break


def summarize(results: list[dict]) -> dict:
    counts = {
        outcome: sum(item["outcome"] == outcome for item in results)
        for outcome in ("pass", "check_failed", "request_error")
    }
    checks: dict[str, dict[str, int]] = {}
    for item in results:
        for name, passed in item.get("checks", {}).items():
            check = checks.setdefault(name, {"passed": 0, "total": 0})
            check["passed"] += int(passed)
            check["total"] += 1
    times = sorted(item["seconds"] for item in results if "checks" in item)
    latency = (
        {
            "p50": round(median(times), 3),
            "p95": times[math.ceil(len(times) * 0.95) - 1],
        }
        if times
        else None
    )
    return {
        "total": len(results),
        **counts,
        "checks": checks,
        "request_errors_by_code": dict(
            Counter(
                item.get("error_code", "request_error")
                for item in results
                if item["outcome"] == "request_error"
            )
        ),
        "latency_seconds": latency,
    }
