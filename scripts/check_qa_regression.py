import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

CITATION_ID = re.compile(r"\[(E\d+)\]")
STUDY_LABEL = r"(?:experiment|study|paper)"
FIRST_STUDY = (
    rf"\b(?:{STUDY_LABEL}\s+1|(?:first|1st)\s+{STUDY_LABEL}"
    r"|can['’]t nobody stop me|nepr|non[-\s\u2010-\u2015]euclidean\s+portal\s+reset)\b"
)
SECOND_STUDY = (
    rf"\b(?:{STUDY_LABEL}\s+2|(?:second|2nd)\s+{STUDY_LABEL}"
    r"|multi[-\s\u2010-\u2015]?user\s+reset\s+controller)\b"
)
COMPARISON_LABEL = re.compile(
    rf"(?P<nepr>{FIRST_STUDY})|(?P<multi_user>{SECOND_STUDY})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExpectedSource:
    name: str
    paper_id: str
    page: int
    ratio: tuple[int, int]
    filename: str


NEPR = ExpectedSource(
    "NEPR",
    "pdf-46a3efa1269a485b036aae4baca46aa3b8f63ab3fe60cb2ecf7023e3eae46b01",
    6,
    (14, 14),
    "Cant_Nobody_Stop_Me_Non-Euclidean_Portal_Reset_for_Continuous_Walking_in_Virtual_Reality.pdf",
)
MULTI_USER = ExpectedSource(
    "Multi-user Reset Controller",
    "pdf-ca67c419d69642cd12b80c2cb02e3fa98b2835317ed227b3fe6413c43231114b",
    7,
    (19, 9),
    "MARR_arxiv.pdf",
)
SINGLE_QUESTION = (
    "How many participants took part in the experiment, and how many were "
    "male and female?"
)
COMPARISON_QUESTION = (
    "What was the number of participants and male-to-female ratio in each experiment?"
)
MISSING_EVIDENCE_QUESTION = (
    "What is the exact SHA-256 digest of the raw participant tracking log used "
    "in this study? Report only a digest explicitly stated in the paper."
)
CASES = (
    ("单篇回答", SINGLE_QUESTION, (NEPR,)),
    ("双篇对比", COMPARISON_QUESTION, (NEPR, MULTI_USER)),
    ("证据不足", MISSING_EVIDENCE_QUESTION, ()),
)


def response_json(response: httpx.Response) -> object:
    if response.is_success:
        return response.json()
    try:
        error = response.json()
    except ValueError:
        error = {}
    if not isinstance(error, dict):
        error = {}
    detail = error.get("diagnostic") or error.get("detail") or response.reason_phrase
    raise RuntimeError(f"HTTP {response.status_code} · {detail}")


def verify_pdf(client: httpx.Client, source: ExpectedSource, citation: dict) -> None:
    path = f"/papers/{source.paper_id}/pdf"
    source_url = citation["source_url"]
    link = urlsplit(source_url)
    expected_path = client.build_request("GET", path).url.path
    pages = parse_qs(link.fragment).get("page")

    if unquote(link.path).lstrip("/") != expected_path.lstrip("/"):
        raise ValueError(
            f"{source.name} 的 PDF 路径有误。预期 {expected_path!r}，"
            f"实际链接 {source_url!r}。"
        )
    if pages != [str(source.page)]:
        raise ValueError(
            f"{source.name} 的 PDF 跳页参数有误。预期 #page={source.page}，"
            f"实际链接 {source_url!r}。"
        )

    with client.stream("GET", path, headers={"Range": "bytes=0-4"}) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").partition(";")[0]
        if content_type != "application/pdf":
            raise ValueError(f"{source.name} 原文接口未返回 PDF。")
        if next(response.iter_bytes(chunk_size=5), b"") != b"%PDF-":
            raise ValueError(f"{source.name} 原文响应缺少 PDF 文件头。")


def has_participant_count(text: str) -> bool:
    return bool(re.search(r"\b(?:28|twenty[- ]eight)\b", text, re.IGNORECASE))


def has_gender_ratio(text: str, ratio: tuple[int, int]) -> bool:
    male, female = ratio
    numeric_ratio = rf"\b{male}\s*[:：/]\s*{female}\b"
    numbers_first = (
        rf"\b{male}\s+(?:were\s+)?(?:males?|men)\b.{{0,50}}"
        rf"\b{female}\s+(?:were\s+)?(?:females?|women)\b"
    )
    labels_first = (
        rf"\b(?:males?|men)\s*[:：]?\s*{male}\b.{{0,50}}"
        rf"\b(?:females?|women)\s*[:：]?\s*{female}\b"
    )
    patterns = (numeric_ratio, numbers_first, labels_first)
    flags = re.IGNORECASE | re.DOTALL
    return any(re.search(pattern, text, flags) for pattern in patterns)


def comparison_claims(answer: str) -> dict[str, str]:
    claims = {NEPR.paper_id: [], MULTI_USER.paper_id: []}
    labels = list(COMPARISON_LABEL.finditer(answer))
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(answer)
        paper_id = NEPR.paper_id if label.lastgroup == "nepr" else MULTI_USER.paper_id
        claims[paper_id].append(answer[label.end() : end].strip())
    return {paper_id: " ".join(parts) for paper_id, parts in claims.items()}


def verify_answer(
    client: httpx.Client, result: dict, sources: tuple[ExpectedSource, ...]
) -> None:
    answerable = result.get("answerable")
    if not isinstance(answerable, bool):
        raise TypeError("answerable 返回类型有误。")
    if not answerable:
        raise ValueError("问答接口将正向用例判为证据不足（answerable=false）。")

    answer = result.get("answer")
    citations = result.get("citations")
    if not isinstance(answer, str) or not isinstance(citations, list):
        raise TypeError("答案或引用返回类型有误。")
    answer = answer.replace("*", "").replace("`", "")
    paper_ids = {source.paper_id for source in sources}
    by_id = {}
    for citation in citations:
        if not isinstance(citation, dict):
            raise TypeError("引用条目的类型有误。")
        evidence_id = citation["evidence_id"]
        if evidence_id in by_id or citation["paper_id"] not in paper_ids:
            raise ValueError(f"引用编号重复或论文超出检索范围（{evidence_id}）。")
        by_id[evidence_id] = citation

    if set(CITATION_ID.findall(answer)) - by_id.keys():
        raise ValueError("答案包含无法在证据列表中找到的引用编号。")

    claims = (
        {sources[0].paper_id: answer}
        if len(sources) == 1
        else comparison_claims(answer)
    )
    for source in sources:
        text = claims[source.paper_id]
        if not text.strip():
            raise ValueError(f"答案缺少可识别的内容（{source.name}）。")
        if not has_participant_count(text) or not has_gender_ratio(text, source.ratio):
            male, female = source.ratio
            raise ValueError(
                f"{source.name} 的答案未匹配 28 人和男女比例 {male}:{female}。"
            )
        matching = [
            citation
            for citation in by_id.values()
            if citation["paper_id"] == source.paper_id
            and citation["page_number"] == source.page
            and has_participant_count(citation["text"])
        ]
        if not matching:
            raise ValueError(f"{source.name} 缺少第 {source.page} 页的人数证据。")
        verify_pdf(client, source, matching[0])


def diagnostic_client() -> httpx.Client:
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    from openai import APIError
    from starlette.exceptions import HTTPException

    from paper_rag.api.main import app
    from paper_rag.generation.answer_parser import AnswerValidationError
    from paper_rag.generation.llm_client import LLMGenerationError

    @app.exception_handler(502)
    async def explain_502(_request: Request, exc: HTTPException) -> JSONResponse:
        cause = exc.__cause__
        if isinstance(cause, AnswerValidationError):
            diagnostic = f"答案校验失败 · {type(cause).__name__} · {str(cause)[:400]}"
        elif isinstance(cause, LLMGenerationError):
            diagnostic = f"模型请求失败 · {cause}"
        elif isinstance(cause, APIError):
            diagnostic = (
                f"模型请求失败 · {type(cause).__name__} · "
                f"status={getattr(cause, 'status_code', None)} · code={cause.code}"
            )
        else:
            diagnostic = str(exc.detail)
        return JSONResponse({"diagnostic": diagnostic}, status_code=502)

    return TestClient(app)


def seed_paper(client: httpx.Client, source: ExpectedSource) -> None:
    root = Path(__file__).resolve().parents[1] / "paper_pdf"
    with (root / source.filename).open("rb") as pdf:
        response = client.post(
            "/papers", files={"file": (source.filename, pdf, "application/pdf")}
        )
    result = response_json(response)
    if not isinstance(result, dict) or not isinstance(result.get("paper"), dict):
        raise TypeError("论文上传返回格式有误。")
    paper = result["paper"]
    if paper.get("paper_id") != source.paper_id or paper.get("status") != "ready":
        raise ValueError(f"演示论文未能建立正确的索引（{source.name}）。")


def run_suite(client: httpx.Client, *, seed_demo: bool = False) -> int:
    try:
        papers = response_json(client.get("/papers"))
        if not isinstance(papers, list):
            raise TypeError("论文列表返回格式有误。")
        ready = {paper["paper_id"] for paper in papers if paper["status"] == "ready"}
        for source in (NEPR, MULTI_USER):
            if source.paper_id not in ready:
                if not seed_demo:
                    raise ValueError(
                        f"论文未入库或索引不可用（{source.name}）。"
                        "可加 --seed-demo 导入仓库附带的 PDF。"
                    )
                seed_paper(client, source)
    except (
        httpx.HTTPError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"FAIL  论文库预检 · {exc}")
        return 1

    failed = 0
    for name, question, sources in CASES:
        result = None
        started = perf_counter()
        try:
            payload = {
                "question": question,
                "paper_ids": [source.paper_id for source in (sources or (NEPR,))],
            }
            response = client.post("/ask", json=payload)
            elapsed = perf_counter() - started
            result = response_json(response)
            if not isinstance(result, dict):
                raise TypeError("问答返回格式有误。")
            if sources:
                verify_answer(client, result, sources)
            elif result.get("answerable") is not False or result.get("citations") != []:
                raise ValueError("预期 answerable=false 且引用列表为空。")
        except (httpx.HTTPError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            failed += 1
            print(f"FAIL  {name} · {exc}")
            if isinstance(result, dict):
                print(f"  实际答案 {result.get('answer')!r}")
                citations = result.get("citations")
                if isinstance(citations, list):
                    for citation in citations:
                        if isinstance(citation, dict):
                            title = citation.get("paper_title")
                            paper_id = citation.get("paper_id")
                            print(
                                f"  [{citation.get('evidence_id')}] {title or paper_id}"
                                f" · 页码 {citation.get('page_number')}"
                            )
        else:
            print(f"PASS  {name} · /ask {elapsed:.2f}s")

    print(f"通过 {len(CASES) - failed}/{len(CASES)}")
    return int(failed > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 PaperPilot API 问答回归用例。")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--timeout", type=int, default=120, help="连接已启动服务时的请求超时秒数"
    )
    parser.add_argument(
        "--in-process", action="store_true", help="本地追查后端 502 原因"
    )
    parser.add_argument(
        "--seed-demo", action="store_true", help="导入仓库附带但尚未就绪的演示论文"
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout 必须为正数")

    if args.in_process:
        client = diagnostic_client()
    else:
        client = httpx.Client(base_url=args.base_url, timeout=args.timeout)
    with client:
        return run_suite(client, seed_demo=args.seed_demo)


if __name__ == "__main__":
    raise SystemExit(main())
