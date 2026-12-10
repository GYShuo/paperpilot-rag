import re
import shutil
from asyncio import CancelledError, Queue, get_running_loop, to_thread, wait_for
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC
from email.utils import format_datetime, parsedate_to_datetime
from functools import cache
from hashlib import file_digest, sha256
from html import escape
from ipaddress import ip_address
from json import dumps
from logging import getLogger
from pathlib import Path
from sqlite3 import Error as SQLiteError
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import urljoin, urlsplit

import pymupdf
from fastapi import FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from paper_rag.api.pdf_location import parse_page_region, render_pdf_location
from paper_rag.api.uploads import store_pdf
from paper_rag.data.import_jobs import ImportJob, ImportJobs, ImportKind, ImportStatus
from paper_rag.data.paper_library import PaperLibrary, PaperRecord
from paper_rag.data.paper_notes import PaperNote, PaperNotes, SavedCitation
from paper_rag.data.pdf_parser import PaperPDFError
from paper_rag.data.reading_history import ReadingHistory
from paper_rag.data.research_topics import (
    ResearchTopic,
    ResearchTopics,
    TopicEvidence,
    TopicListItem,
)
from paper_rag.data.storage import storage_paths
from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    CalculationStep,
    NumericEvidenceError,
)
from paper_rag.generation.comparison_arithmetic import requested_arithmetic
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.follow_up import resolve_follow_up
from paper_rag.generation.llm_client import (
    LLMClient,
    LLMGenerationError,
    ModelErrorCode,
)
from paper_rag.generation.prompt_builder import numbered_table_references
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.import_worker import run_import_worker
from paper_rag.pipeline.paper_comparison import compare_papers
from paper_rag.pipeline.paper_importer import import_paper_pdf
from paper_rag.pipeline.question_scope import exact_title_focus
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.pipeline.study_scope import answer_study_scope
from paper_rag.pipeline.table_arithmetic import answer_table_arithmetic
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.library_retriever import load_library_retriever
from paper_rag.retrieval.paper_retriever import PaperRetriever, PaperRetrieverCache
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore

QA_ERROR_HEADER = "X-PaperPilot-Error"
logger = getLogger(__name__)
MAX_PDF_PAGES = 250
TOPIC_EVIDENCE_MARKER = re.compile(r"〔证据 ([1-9][0-9]{0,11})〕")
MODEL_ERRORS: dict[ModelErrorCode, tuple[int, str]] = {
    "model_timeout": (504, "模型服务响应超时，请稍后重试。"),
    "model_rate_limited": (429, "模型服务达到请求限额，请稍后重试。"),
    "model_unavailable": (502, "模型服务调用失败，请稍后重试。"),
    "model_request_rejected": (502, "模型服务拒绝了请求，请检查模型配置。"),
    "model_invalid_response": (502, "模型返回了无法处理的结果，请重试。"),
    "model_response_truncated": (502, "模型输出未完成，请缩小问题后重试。"),
}


def valid_retry_after(value: str | None) -> str | None:
    if value is None or not value.isascii() or not value.isprintable():
        return None
    value = value.strip()
    if value.isdecimal():
        return value if len(value) <= 10 else None
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is not None:
            return format_datetime(date.astimezone(UTC), usegmt=True)
    except (ValueError, OverflowError):
        return None
    return None


def model_error_response(error: LLMGenerationError) -> HTTPException:
    status, detail = MODEL_ERRORS[error.code]
    headers = {QA_ERROR_HEADER: error.code}
    if error.code == "model_rate_limited" and (
        retry_after := valid_retry_after(error.retry_after)
    ):
        headers["Retry-After"] = retry_after
    return HTTPException(status_code=status, detail=detail, headers=headers)


class PaperResponse(BaseModel):
    paper_id: str
    title: str
    status: str
    created_at: str
    reading_page: int | None = Field(None, exclude_if=lambda page: page is None)


class UploadResponse(BaseModel):
    paper: PaperResponse
    reused_index: bool


class ImportResponse(BaseModel):
    paper_id: str
    filename: str
    status: ImportStatus
    error: str | None
    attempts: int
    kind: ImportKind


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4096)
    paper_ids: list[str] = Field(min_length=1, max_length=8)
    save_to_history: bool = False
    follow_up_to: int | None = Field(default=None, gt=0)
    topic_id: int | None = Field(default=None, gt=0, le=2**63 - 1)


class CitationResponse(BaseModel):
    evidence_id: str
    paper_id: str
    paper_title: str
    page: str
    page_number: int
    source_url: str
    text: str
    kind: Literal["text", "table"] = "text"
    location_url: str | None = None
    ocr: bool = False


class ClaimCitationResponse(BaseModel):
    evidence_id: str
    quote: str
    precise: bool = True


class ClaimResponse(BaseModel):
    text: str
    citations: list[ClaimCitationResponse]


class PaperReference(BaseModel):
    paper_id: str
    title: str


class ModelInfo(BaseModel):
    name: str
    connection: Literal["loopback", "remote"]


class ModelHealthResponse(BaseModel):
    ready: bool
    status: Literal["ready", "unavailable", "unconfigured"]
    model: ModelInfo | None = None
    detail: str
    hint: str | None = None


class PaperUpdate(BaseModel):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
    ]


class FollowUpReference(BaseModel):
    history_id: int
    question: str


class TopicReference(BaseModel):
    id: int
    title: str


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    citations: list[CitationResponse]
    claims: list[ClaimResponse] | None = None
    missing_papers: list[PaperReference] = Field(default_factory=list)
    model: ModelInfo | None = None
    paper_scope: list[PaperReference] = Field(default_factory=list)
    history_id: int | None = None
    follow_up: FollowUpReference | None = None
    topic: TopicReference | None = None
    resolved_question: str | None = None
    calculations: list[CalculationStep] = Field(default_factory=list)
    comparison_note: str | None = None


class ReadingHistoryEntry(BaseModel):
    id: int
    created_at: str
    question: str
    result: AskResponse


class ReadingHistoryPage(BaseModel):
    entries: list[ReadingHistoryEntry]
    next_before: int | None = None


class PaperNoteUpdate(BaseModel):
    text: str = Field(max_length=20000)
    version: int = Field(ge=0)


class ReadingPosition(BaseModel):
    page_number: Annotated[int, Field(strict=True, ge=1)] | None


class BookmarkResponse(BaseModel):
    id: int
    question: str
    citation: CitationResponse
    created_at: str


class NotebookResponse(BaseModel):
    note: PaperNote
    bookmarks: list[BookmarkResponse]
    reading_page: int | None = Field(None, exclude_if=lambda page: page is None)
    next_before: int | None = None


class TopicCreate(BaseModel):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
    ]


class TopicEdit(TopicCreate):
    text: Annotated[str, Field(max_length=20000)]
    version: Annotated[int, Field(ge=0, le=2**63 - 1)]


class TopicPapers(BaseModel):
    paper_ids: list[str] = Field(min_length=1, max_length=200)


class TopicEvidenceResponse(BaseModel):
    number: int
    question: str
    citation: CitationResponse


class TopicResponse(BaseModel):
    id: int
    title: str
    text: str
    version: int
    papers: list[PaperResponse]
    evidence: list[TopicEvidenceResponse]


class TopicSearchHit(BaseModel):
    kind: Literal["summary", "note", "bookmark", "summary_evidence"]
    paper_id: str | None
    title: str
    snippet: str
    matched_question: bool
    number: int | None
    page_number: int | None = None
    location_url: str | None = None


class TopicSearchPage(BaseModel):
    results: list[TopicSearchHit]
    next_offset: int | None = None


TopicID = Annotated[int, PathParam(gt=0, le=2**63 - 1)]


def bookmark_response(item: SavedCitation) -> BookmarkResponse:
    return BookmarkResponse(
        id=item.id,
        question=item.question,
        citation=CitationResponse.model_validate_json(item.citation_json),
        created_at=item.created_at,
    )


def topic_evidence_response(item: TopicEvidence) -> TopicEvidenceResponse:
    return TopicEvidenceResponse(
        number=item.number,
        question=item.question,
        citation=CitationResponse.model_validate_json(item.citation_json),
    )


def citation_fingerprint(citation: CitationResponse) -> str:
    return sha256(
        dumps(
            [citation.page_number, citation.kind, citation.location_url, citation.text]
        ).encode("utf-8")
    ).hexdigest()


def citation_location(request: Request, citation: CitationResponse) -> str:
    return urljoin(str(request.base_url), citation.location_url or citation.source_url)


def citation_label(citation: CitationResponse) -> str:
    label = [f"第 {citation.page_number} 页"]
    if citation.kind == "table":
        label.append("表格行")
    if citation.ocr:
        label.append("OCR 转录")
    return " · ".join(label)


def markdown_quote(text: str) -> str:
    return "\n".join(f"> {escape(line, quote=False)}" for line in text.splitlines())


def markdown_title(text: str) -> str:
    return escape(" ".join(text.split()), quote=False)


def markdown_attachment(sections: list[str], filename: str) -> Response:
    return Response(
        "\n\n".join(sections) + "\n",
        media_type="text/markdown",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


def model_info(config: LLMConfig) -> ModelInfo:
    host = (config.base_url.host or "").strip("[]")
    try:
        loopback = ip_address(host).is_loopback
    except ValueError:
        loopback = host.rstrip(".").casefold() == "localhost"
    return ModelInfo(name=config.model, connection="loopback" if loopback else "remote")


def paper_response(record: PaperRecord) -> PaperResponse:
    status = record.status
    if status == "ready" and not WindowedIndexStore(record.index_dir).exists():
        status = "unavailable"

    return PaperResponse(
        paper_id=record.paper_id,
        title=record.title,
        status=status,
        created_at=record.created_at,
        reading_page=record.reading_page,
    )


def _sse_event(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {dumps(payload, ensure_ascii=False)}\n\n"


def _remove_file_and_empty_parent(file_path: Path, root: Path) -> None:
    try:
        resolved_file = file_path.resolve()
        resolved_root = root.resolve()
        if resolved_file != resolved_root and resolved_file.is_relative_to(resolved_root):
            resolved_file.unlink(missing_ok=True)
            parent = resolved_file.parent
            if parent != resolved_root and parent.is_relative_to(resolved_root):
                try:
                    parent.rmdir()
                except OSError:
                    pass
        else:
            file_path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Unable to remove paper PDF: %s", file_path)


def _remove_index_dir(target: Path, index_root: Path) -> None:
    try:
        resolved_target = target.resolve()
        resolved_root = index_root.resolve()
    except OSError:
        return
    if (
        resolved_target == resolved_root
        or resolved_root.is_relative_to(resolved_target)
        or resolved_target == Path(resolved_target.anchor)
    ):
        return
    shutil.rmtree(resolved_target, ignore_errors=True)


class _RequestCancelled(Exception):
    pass


class _CancellableStreamingResponse(StreamingResponse):
    def __init__(self, *args, on_close, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def verified_pdf_data(record: PaperRecord) -> bytes:
    try:
        data = Path(record.pdf_path).read_bytes()
    except (FileNotFoundError, IsADirectoryError) as exc:
        raise HTTPException(status_code=404, detail="原文 PDF 不可用。") from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail="原文 PDF 无法读取。") from exc
    if sha256(data).hexdigest() != record.sha256:
        raise HTTPException(status_code=409, detail="原文 PDF 已变化，请重新入库。")
    return data


def create_app(
    db_path: Path | None = None,
    index_root: Path | None = None,
    upload_root: Path | None = None,
    *,
    process_imports: bool = True,
) -> FastAPI:
    paths = storage_paths()
    db_path = paths.database if db_path is None else db_path
    index_root = paths.indexes if index_root is None else index_root
    upload_root = paths.uploads if upload_root is None else upload_root
    library = PaperLibrary(db_path)
    jobs = ImportJobs(db_path)
    history = ReadingHistory(db_path)
    notes = PaperNotes(db_path)
    topics = ResearchTopics(db_path)
    staging_lock = Lock()
    import_lock = Lock()
    embedder_init_lock = Lock()
    retriever_cache = PaperRetrieverCache(maxsize=32)
    token_counter_lock = Lock()
    token_counters: dict[str, tuple[object, PromptTokenCounter]] = {}
    llm_client_lock = Lock()
    cached_llm_client: tuple[object, LLMClient] | None = None
    active_uploads_lock = Lock()
    active_uploads: dict[str, int] = {}

    @cache
    def get_embedder() -> TextEmbedder:
        return TextEmbedder()

    def get_token_counter(model: str) -> PromptTokenCounter:
        counter_cls = PromptTokenCounter
        with token_counter_lock:
            cached = token_counters.get(model)
            if cached is not None and cached[0] is counter_cls:
                return cached[1]
            counter = counter_cls(model)
            token_counters[model] = (counter_cls, counter)
            return counter

    def get_llm_client(config: LLMConfig) -> LLMClient:
        nonlocal cached_llm_client
        client_cls = LLMClient
        with llm_client_lock:
            if cached_llm_client is not None:
                cached_cls, current = cached_llm_client
                if cached_cls is client_cls and current.config == config:
                    return current
                old_client = current
            else:
                old_client = None
            client = client_cls(config)
            cached_llm_client = (client_cls, client)
        if old_client is not None:
            old_client.close()
        return client

    def close_runtime_resources() -> None:
        nonlocal cached_llm_client
        with llm_client_lock:
            old_client = cached_llm_client[1] if cached_llm_client is not None else None
            cached_llm_client = None
        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                logger.exception("Unable to close cached LLM client")
        with token_counter_lock:
            token_counters.clear()
        retriever_cache.clear()
        get_embedder.cache_clear()

    def import_queued_pdf(job: ImportJob) -> None:
        with import_lock:
            import_paper_pdf(
                Path(job.pdf_path),
                library,
                index_root,
                title_fallback=(
                    job.filename if job.kind == "rebuild" else Path(job.filename).stem
                ),
                max_pages=MAX_PDF_PAGES,
                expected_paper_id=job.paper_id,
                rebuild=job.kind == "rebuild",
            )
        retriever_cache.invalidate(job.paper_id)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop: Event | None = None
        worker: Thread | None = None
        if process_imports:
            stop = Event()
            worker = Thread(
                target=run_import_worker,
                args=(jobs, import_queued_pdf, stop),
                name="paper-import-worker",
                daemon=True,
            )
            worker.start()
        try:
            yield
        finally:
            if stop is not None and worker is not None:
                stop.set()
                await to_thread(worker.join, 1)
            close_runtime_resources()

    app = FastAPI(title="PaperPilot API", lifespan=lifespan)

    def get_papers(paper_ids: list[str]) -> list[PaperRecord]:
        records = {record.paper_id: record for record in library.list_papers()}
        selected = []
        for paper_id in paper_ids:
            record = records.get(paper_id)
            if record is None:
                raise HTTPException(
                    status_code=404, detail=f"Unknown paper: {paper_id}"
                )
            selected.append(record)
        return selected

    @app.get("/model")
    def get_model(response: Response) -> ModelInfo:
        try:
            config = LLMConfig()
        except ValueError as exc:
            raise HTTPException(status_code=503, detail="问答模型配置不可用。") from exc
        response.headers["Cache-Control"] = "no-store"
        return model_info(config)

    @app.get("/model/health")
    def get_model_health(response: Response) -> ModelHealthResponse:
        response.headers["Cache-Control"] = "no-store"
        try:
            config = LLMConfig()
        except ValueError:
            return ModelHealthResponse(
                ready=False,
                status="unconfigured",
                model=None,
                detail="问答模型配置不可用。",
                hint="请检查 .env 中的 LLM_BASE_URL、LLM_API_KEY 与 LLM_MODEL 配置。",
            )
        health = get_llm_client(config).check_health()
        return ModelHealthResponse(
            ready=health.ready,
            status=health.status,
            model=model_info(config),
            detail=health.detail,
            hint=health.hint,
        )

    def get_import_job(paper_id: str) -> ImportJob:
        job = jobs.get(paper_id)
        if job is None:
            raise HTTPException(status_code=404, detail="找不到该导入任务。")
        return job

    @app.get("/paper-imports", response_model=list[ImportResponse])
    def list_import_jobs() -> list[ImportJob]:
        return jobs.list()

    @app.get("/paper-imports/{paper_id}", response_model=ImportResponse)
    def get_import(paper_id: str) -> ImportJob:
        return get_import_job(paper_id)

    @app.post("/paper-imports", status_code=202, response_model=ImportResponse)
    def enqueue_paper(file: UploadFile) -> ImportJob:
        stored = store_pdf(file, upload_root / "queued", staging_lock, stable_name=True)
        return jobs.enqueue(stored.paper_id, stored.filename, stored.path)

    @app.post(
        "/paper-imports/{paper_id}/retry",
        status_code=202,
        response_model=ImportResponse,
    )
    def retry_import(paper_id: str) -> ImportJob:
        job = get_import_job(paper_id)
        if job.status == "ready":
            raise HTTPException(status_code=409, detail="这篇论文已入库。")
        jobs.retry(paper_id)
        return get_import_job(paper_id)

    @app.get("/papers")
    def list_papers(include_archived: bool = False) -> list[PaperResponse]:
        return [
            paper_response(record)
            for record in library.list_papers()
            if include_archived or record.status != "archived"
        ]

    @app.get("/papers/{paper_id}")
    def get_paper(paper_id: str) -> PaperResponse:
        return paper_response(get_papers([paper_id])[0])

    @app.patch("/papers/{paper_id}", response_model=PaperResponse)
    def update_paper(paper_id: str, payload: PaperUpdate) -> PaperResponse:
        record = library.update_title(paper_id, payload.title)
        if record is None:
            raise HTTPException(status_code=404, detail="找不到该论文。")
        return paper_response(record)

    @app.delete("/papers/{paper_id}", status_code=204)
    def delete_paper(paper_id: str) -> None:
        with active_uploads_lock:
            uploading = active_uploads.get(paper_id, 0) > 0
        if uploading:
            raise HTTPException(
                status_code=409, detail="该论文正在导入或重建索引，请稍后再删除。"
            )
        outcome = library.delete_paper(paper_id)
        if outcome.status == "not_found":
            raise HTTPException(status_code=404, detail="找不到该论文。")
        if outcome.status == "importing":
            raise HTTPException(
                status_code=409, detail="该论文正在导入或重建索引，请稍后再删除。"
            )

        retriever_cache.invalidate(paper_id)
        record = outcome.record
        if record is not None:
            _remove_file_and_empty_parent(Path(record.pdf_path), upload_root)
            if outcome.job_pdf_path:
                _remove_file_and_empty_parent(Path(outcome.job_pdf_path), upload_root)
            _remove_index_dir(Path(record.index_dir), index_root)

    @app.put("/papers/{paper_id}/reading-position")
    def set_reading_position(
        paper_id: str, position: ReadingPosition
    ) -> ReadingPosition:
        paper = get_papers([paper_id])[0]
        if position.page_number is not None:
            data = verified_pdf_data(paper)
            try:
                with import_lock, pymupdf.open(stream=data, filetype="pdf") as document:
                    pages = document.page_count
            except (RuntimeError, ValueError) as exc:
                raise HTTPException(
                    status_code=503, detail="无法读取 PDF 页数。"
                ) from exc
            if position.page_number > pages:
                raise HTTPException(
                    status_code=422, detail=f"这份 PDF 共有 {pages} 页。"
                )
        library.set_reading_position(paper_id, position.page_number)
        return position

    @app.get("/papers/{paper_id}/notebook")
    def read_notebook(
        paper_id: str,
        response: Response,
        limit: Annotated[int, Query(ge=1, le=40)] = 16,
        before: Annotated[int | None, Query(gt=0)] = None,
    ) -> NotebookResponse:
        paper = get_papers([paper_id])[0]
        note, bookmarks = notes.read_notebook(paper_id, limit=limit + 1, before=before)
        response.headers["Cache-Control"] = "no-store"
        return NotebookResponse(
            note=note,
            bookmarks=[bookmark_response(item) for item in bookmarks[:limit]],
            reading_page=paper.reading_page,
            next_before=bookmarks[limit - 1].id if len(bookmarks) > limit else None,
        )

    def notebook_markdown(
        paper: PaperRecord, request: Request, heading: str
    ) -> list[str]:
        note, bookmarks = notes.read_notebook(paper.paper_id)
        original = request.url_for("get_paper_pdf", paper_id=paper.paper_id)
        sections = [
            f"{heading} {markdown_title(paper.title)}",
            f"[打开论文原文](<{original}>)",
            f"{heading}# 阅读笔记",
            note.text or "暂无笔记。",
            f"{heading}# 收藏引用",
        ]
        if not bookmarks:
            sections.append("暂无收藏。")
        for item in bookmarks:
            citation = CitationResponse.model_validate_json(item.citation_json)
            url = citation_location(request, citation)
            sections.extend(
                [
                    f"[{citation_label(citation)}](<{url}>)",
                    markdown_quote(citation.text),
                    f"来源问题\n\n{markdown_quote(item.question)}",
                ]
            )
        return sections

    @app.get("/papers/{paper_id}/notebook.md")
    def export_notebook(paper_id: str, request: Request) -> Response:
        paper = get_papers([paper_id])[0]
        return markdown_attachment(
            notebook_markdown(paper, request, "#"), f"paperpilot-{paper.sha256[:12]}.md"
        )

    @app.put("/papers/{paper_id}/notebook")
    def update_note(paper_id: str, payload: PaperNoteUpdate) -> PaperNote:
        get_papers([paper_id])
        updated = notes.save_note(paper_id, payload.text, payload.version)
        if updated is None:
            raise HTTPException(status_code=409, detail="笔记已在别处更新。")
        return updated

    @app.delete("/papers/{paper_id}/bookmarks/{bookmark_id}", status_code=204)
    def delete_bookmark(paper_id: str, bookmark_id: int) -> None:
        get_papers([paper_id])
        notes.remove_bookmark(paper_id, bookmark_id)

    def topic_sources(topic_id: int) -> tuple[ResearchTopic, list[PaperRecord]]:
        stored = topics.get(topic_id)
        if stored is None:
            raise HTTPException(status_code=404, detail="找不到这个研究专题。")
        topic, paper_ids = stored
        papers = sorted(get_papers(paper_ids), key=lambda paper: paper.title.casefold())
        return topic, papers

    def topic_response(
        topic: ResearchTopic, papers: list[PaperRecord]
    ) -> TopicResponse:
        return TopicResponse(
            id=topic.id,
            title=topic.title,
            text=topic.text,
            version=topic.version,
            papers=[paper_response(paper) for paper in papers],
            evidence=[
                topic_evidence_response(item) for item in topics.list_evidence(topic.id)
            ],
        )

    @app.get("/topics")
    def list_topics(response: Response) -> list[TopicListItem]:
        response.headers["Cache-Control"] = "no-store"
        return topics.list_topics()

    @app.post("/topics", status_code=201)
    def create_topic(payload: TopicCreate) -> TopicResponse:
        return topic_response(topics.create(payload.title), [])

    @app.get("/topics/{topic_id}.md")
    def export_topic(topic_id: TopicID, request: Request) -> Response:
        topic, papers = topic_sources(topic_id)
        evidence = {
            str(item.number): topic_evidence_response(item)
            for item in topics.list_evidence(topic_id)
        }
        cited: dict[str, TopicEvidenceResponse] = {}

        def insert_source(match: re.Match[str]) -> str:
            number = match[1]
            source = evidence.get(number)
            if source is None:
                return match[0]
            cited[number] = source
            return f"[证据 {number}](<{citation_location(request, source.citation)}>)"

        sections = [
            f"# {markdown_title(topic.title)}",
            "## 研究小结",
            TOPIC_EVIDENCE_MARKER.sub(insert_source, topic.text) or "暂无小结。",
        ]
        if cited:
            sections.append("### 小结证据")
        for number, source in cited.items():
            citation = source.citation
            sections.extend(
                [
                    f"**证据 {number}** · {markdown_title(citation.paper_title)}",
                    f"[{citation_label(citation)}](<{citation_location(request, citation)}>)",
                    markdown_quote(citation.text),
                    f"来源问题\n\n{markdown_quote(source.question)}",
                ]
            )
        for paper in papers:
            sections.extend(notebook_markdown(paper, request, "##"))
        return markdown_attachment(sections, f"paperpilot-topic-{topic_id}.md")

    @app.get("/topics/{topic_id}")
    def read_topic(topic_id: TopicID, response: Response) -> TopicResponse:
        response.headers["Cache-Control"] = "no-store"
        return topic_response(*topic_sources(topic_id))

    @app.get("/topics/{topic_id}/search")
    def search_topic(
        topic_id: TopicID,
        response: Response,
        q: Annotated[str, Query(min_length=1, max_length=120)],
        limit: Annotated[int, Query(ge=1, le=40)] = 16,
        offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
    ) -> TopicSearchPage:
        topic_sources(topic_id)
        response.headers["Cache-Control"] = "no-store"
        matches = topics.search(topic_id, q, limit=limit + 1, offset=offset)
        hits = []
        for match in matches[:limit]:
            citation = (
                CitationResponse.model_validate_json(match.citation_json)
                if match.citation_json
                else None
            )
            hits.append(
                TopicSearchHit(
                    kind=match.kind,
                    paper_id=match.paper_id,
                    title=match.title,
                    snippet=match.snippet,
                    matched_question=match.matched_question,
                    number=match.number,
                    page_number=citation.page_number if citation else None,
                    location_url=citation.location_url if citation else None,
                )
            )
        return TopicSearchPage(
            results=hits,
            next_offset=offset + limit if len(matches) > limit else None,
        )

    @app.put("/topics/{topic_id}")
    def update_topic(topic_id: TopicID, payload: TopicEdit) -> ResearchTopic:
        result = topics.update(topic_id, payload.title, payload.text, payload.version)
        if result is None:
            topic_sources(topic_id)
            raise HTTPException(status_code=409, detail="专题已在别处更新。")
        return result

    @app.post("/topics/{topic_id}/evidence/{bookmark_id}")
    def attach_topic_evidence(
        topic_id: TopicID, bookmark_id: Annotated[int, PathParam(gt=0, le=2**63 - 1)]
    ) -> TopicEvidenceResponse:
        bookmark = notes.get_bookmark(bookmark_id)
        if bookmark is None:
            raise HTTPException(status_code=404, detail="找不到这条收藏引用。")
        citation = CitationResponse.model_validate_json(bookmark.citation_json)
        source = topics.capture_evidence(
            topic_id,
            citation.paper_id,
            citation_fingerprint(citation),
            question=bookmark.question,
            citation_json=bookmark.citation_json,
        )
        if source is None:
            topic_sources(topic_id)
            raise HTTPException(
                status_code=409, detail="请先把证据所在的论文加入当前专题。"
            )
        return topic_evidence_response(source)

    @app.put("/topics/{topic_id}/papers")
    def add_topic_papers(topic_id: TopicID, payload: TopicPapers) -> TopicResponse:
        get_papers(payload.paper_ids)
        if not topics.add_papers(topic_id, payload.paper_ids):
            raise HTTPException(status_code=404, detail="找不到这个研究专题。")
        return topic_response(*topic_sources(topic_id))

    @app.delete("/topics/{topic_id}/papers/{paper_id}", status_code=204)
    def remove_topic_paper(topic_id: TopicID, paper_id: str) -> None:
        topic_sources(topic_id)
        topics.remove_paper(topic_id, paper_id)

    @app.delete("/topics/{topic_id}", status_code=204)
    def delete_topic(topic_id: TopicID) -> None:
        if not topics.delete(topic_id):
            raise HTTPException(status_code=404, detail="找不到这个研究专题。")

    @app.post("/papers/{paper_id}/archive")
    def archive_paper(paper_id: str) -> PaperResponse:
        record = library.set_archived(paper_id, True)
        if record is None:
            raise HTTPException(status_code=404, detail="找不到该论文。")
        retriever_cache.invalidate(paper_id)
        return paper_response(record)

    @app.post("/papers/{paper_id}/restore")
    def restore_paper(paper_id: str) -> PaperResponse:
        record = library.set_archived(paper_id, False)
        if record is None:
            raise HTTPException(status_code=404, detail="找不到该论文。")
        return paper_response(record)

    @app.post(
        "/papers/{paper_id}/reindex", status_code=202, response_model=ImportResponse
    )
    def reindex_paper(paper_id: str) -> ImportJob:
        record = get_papers([paper_id])[0]
        pdf_path = Path(record.pdf_path)
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="原文 PDF 不可用。")
        job = jobs.enqueue_rebuild(paper_id, record.title, pdf_path)
        retriever_cache.invalidate(paper_id)
        return job

    @app.get(
        "/papers/{paper_id}/pdf",
        response_class=FileResponse,
        responses={200: {"content": {"application/pdf": {}}}},
    )
    def get_paper_pdf(paper_id: str) -> FileResponse:
        record = get_papers([paper_id])[0]
        pdf_path = Path(record.pdf_path)

        try:
            with pdf_path.open("rb") as source:
                fingerprint = file_digest(source, "sha256").hexdigest()
        except (FileNotFoundError, IsADirectoryError) as exc:
            raise HTTPException(
                status_code=404, detail="Source PDF is missing."
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=503, detail="Source PDF is unreadable."
            ) from exc

        if fingerprint != record.sha256:
            raise HTTPException(
                status_code=409, detail="Source PDF differs from the indexed version."
            )

        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=pdf_path.name,
            content_disposition_type="inline",
        )

    @app.get("/papers/{paper_id}/pdf-location", response_class=HTMLResponse)
    def show_pdf_location(
        paper_id: str,
        request: Request,
        page: Annotated[int, Query(ge=1, le=MAX_PDF_PAGES)],
        box: Annotated[str, Query(max_length=120)],
        quad: Annotated[str | None, Query(max_length=200)] = None,
    ) -> HTMLResponse:
        record = get_papers([paper_id])[0]
        try:
            region = parse_page_region(box, quad)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="表格行坐标无效。") from exc
        data = verified_pdf_data(record)

        pdf_url = request.url_for("get_paper_pdf", paper_id=paper_id).path
        try:
            with import_lock:
                html = render_pdf_location(
                    data, page, region, record.title, f"{pdf_url}#page={page}"
                )
        except IndexError as exc:
            raise HTTPException(
                status_code=404, detail="找不到引用的 PDF 页。"
            ) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="无法生成表格行预览。") from exc
        return HTMLResponse(
            html,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'",
            },
        )

    @app.post("/papers", status_code=201, responses={200: {"model": UploadResponse}})
    def upload_paper(file: UploadFile, response: Response) -> UploadResponse:
        with import_lock:
            stored = store_pdf(file, upload_root, staging_lock)
            with active_uploads_lock:
                active_uploads[stored.paper_id] = (
                    active_uploads.get(stored.paper_id, 0) + 1
                )
            try:
                record, reused = import_paper_pdf(
                    stored.path, library, index_root, max_pages=MAX_PDF_PAGES
                )
            except PaperPDFError as exc:
                if stored.created:
                    stored.path.unlink(missing_ok=True)
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            finally:
                with active_uploads_lock:
                    remaining = active_uploads.get(stored.paper_id, 0) - 1
                    if remaining <= 0:
                        active_uploads.pop(stored.paper_id, None)
                    else:
                        active_uploads[stored.paper_id] = remaining

        if not reused:
            retriever_cache.invalidate(record.paper_id)
        if reused:
            response.status_code = 200
        return UploadResponse(paper=paper_response(record), reused_index=reused)

    @app.post("/reading-history/{entry_id}/bookmarks/{evidence_id}")
    def bookmark_citation(entry_id: int, evidence_id: str) -> BookmarkResponse:
        entry = history.get(entry_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="找不到这条阅读记录。")
        result = AskResponse.model_validate_json(entry.result_json)
        citation = next(
            (item for item in result.citations if item.evidence_id == evidence_id), None
        )
        if citation is None:
            raise HTTPException(status_code=404, detail="这条阅读记录没有该引用。")
        get_papers([citation.paper_id])
        return bookmark_response(
            notes.save_bookmark(
                citation.paper_id,
                citation_fingerprint(citation),
                entry.question,
                citation.model_dump_json(),
            )
        )

    @app.get("/reading-history")
    def list_reading_history(
        response: Response,
        limit: Annotated[int, Query(ge=1, le=40)] = 12,
        before: Annotated[int | None, Query(gt=0)] = None,
        q: Annotated[str, Query(max_length=120)] = "",
        topic_id: Annotated[int | None, Query(gt=0, le=2**63 - 1)] = None,
    ) -> ReadingHistoryPage:
        if topic_id is not None and topics.get(topic_id) is None:
            raise HTTPException(status_code=404, detail="找不到这个研究专题。")
        records = history.list_recent(
            limit=limit + 1, before=before, query=q, topic_id=topic_id
        )
        response.headers["Cache-Control"] = "no-store"
        entries = [
            ReadingHistoryEntry(
                id=record.id,
                created_at=record.created_at,
                question=record.question,
                result=AskResponse.model_validate_json(record.result_json).model_copy(
                    update={
                        "topic": TopicReference(
                            id=record.topic_id, title=record.topic_title
                        )
                        if record.topic_id is not None
                        and record.topic_title is not None
                        else None
                    }
                ),
            )
            for record in records[:limit]
        ]
        return ReadingHistoryPage(
            entries=entries,
            next_before=entries[-1].id if len(records) > limit else None,
        )

    @dataclass
    class _PreparedAsk:
        paper_ids: list[str]
        selected: list[PaperRecord]
        topic_id: int | None
        topic_ref: TopicReference | None
        previous: object | None
        previous_result: AskResponse | None
        retrieval_question: str | None
        config: LLMConfig
        counter: PromptTokenCounter
        budget: ContextBudget
        titles: dict[str, str]

    def prepare_ask(payload: AskRequest) -> _PreparedAsk:
        paper_ids = list(dict.fromkeys(payload.paper_ids))
        topic_id = payload.topic_id
        topic_ref = None
        previous = None
        previous_result = None
        if payload.follow_up_to is not None:
            previous = history.get(payload.follow_up_to)
            if previous is None:
                raise HTTPException(status_code=404, detail="找不到这条阅读记录。")
            previous_result = AskResponse.model_validate_json(previous.result_json)
            if topic_id is not None and topic_id != previous.topic_id:
                raise HTTPException(
                    status_code=409, detail="追问须沿用原问答所在的专题。"
                )
            topic_id = previous.topic_id
            original_scope = [item.paper_id for item in previous_result.paper_scope]
            if set(original_scope) != set(paper_ids):
                raise HTTPException(
                    status_code=409, detail="追问使用原论文范围，请恢复选择或取消追问。"
                )
            paper_ids = original_scope
        if topic_id is not None:
            stored = topics.get(topic_id)
            if stored is None:
                raise HTTPException(status_code=404, detail="找不到这个研究专题。")
            topic, member_ids = stored
            if not set(paper_ids).issubset(member_ids):
                raise HTTPException(
                    status_code=409, detail="请从当前专题选择论文，或退出专题后提问。"
                )
            topic_ref = TopicReference(id=topic.id, title=topic.title)
        selected = get_papers(paper_ids)
        retrieval_question = None
        if len(selected) > 1 and (
            focus := exact_title_focus(
                payload.question, {record.paper_id: record.title for record in selected}
            )
        ):
            focused_id, retrieval_question = focus
            selected = [record for record in selected if record.paper_id == focused_id]
            paper_ids = [focused_id]
        for record in selected:
            if record.status == "archived":
                raise HTTPException(
                    status_code=409, detail=f"论文已归档：{record.title}。"
                )
            if paper_response(record).status != "ready":
                raise HTTPException(
                    status_code=503,
                    detail=f"Paper index is unavailable: {record.paper_id}",
                )

        try:
            config = LLMConfig()
            counter = get_token_counter(config.model)
            if len(selected) == 1:
                budget = ContextBudget(
                    max_completion_tokens=config.max_completion_tokens
                )
            else:
                budget = ContextBudget.for_comparison(config.max_completion_tokens)
        except ValueError as exc:
            raise HTTPException(
                status_code=503, detail="LLM configuration is invalid."
            ) from exc

        titles = {record.paper_id: record.title for record in selected}
        return _PreparedAsk(
            paper_ids=paper_ids,
            selected=selected,
            topic_id=topic_id,
            topic_ref=topic_ref,
            previous=previous,
            previous_result=previous_result,
            retrieval_question=retrieval_question,
            config=config,
            counter=counter,
            budget=budget,
            titles=titles,
        )

    def execute_ask(
        payload: AskRequest,
        prepared: _PreparedAsk,
        request: Request,
        *,
        on_stage=None,
        cancel_event: Event | None = None,
    ) -> tuple[AskResponse, dict[str, float]]:
        started = perf_counter()
        paper_ids = prepared.paper_ids
        selected = prepared.selected
        topic_id = prepared.topic_id
        topic_ref = prepared.topic_ref
        previous = prepared.previous
        previous_result = prepared.previous_result
        retrieval_question = prepared.retrieval_question
        config = prepared.config
        counter = prepared.counter
        budget = prepared.budget
        titles = prepared.titles

        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise _RequestCancelled()

        qa_start = perf_counter()
        client = get_llm_client(config)
        resolved_question = None
        try:
            question = payload.question
            if previous is not None and previous_result is not None:
                check_cancelled()
                if on_stage is not None:
                    on_stage("解析追问")
                check_cancelled()
                resolved_question = resolve_follow_up(
                    client,
                    previous_question=previous_result.resolved_question
                    or previous.question,
                    previous_answer=previous_result.answer
                    if previous_result.answerable
                    else "",
                    question=question,
                )
                if resolved_question is None:
                    raise HTTPException(
                        status_code=422, detail="请补充追问指的对象或指标。"
                    )
                question = resolved_question
                retrieval_question = None
            answer = None
            index_start = perf_counter()
            try:
                if len(selected) == 1:
                    store = WindowedIndexStore(selected[0].index_dir)
                    check_cancelled()
                    if (
                        on_stage is not None
                        and requested_arithmetic(question)
                        and numbered_table_references(question)
                    ):
                        on_stage("检索 1 篇论文")
                    answer = answer_table_arithmetic(store, paper_ids[0], question)
                if answer is None:
                    check_cancelled()
                    with embedder_init_lock:
                        embedder = get_embedder()
                    if len(selected) == 1:
                        check_cancelled()
                        retriever = retriever_cache.get_or_load(
                            selected[0].paper_id,
                            selected[0].index_dir,
                            embedder,
                            loader=lambda store, active_embedder: (
                                PaperRetriever.from_store(
                                    store, active_embedder, show_progress_bar=False
                                )
                            ),
                        )
                    else:
                        check_cancelled()
                        library_retriever, titles = load_library_retriever(
                            library, embedder, paper_ids
                        )
            except (OSError, EOFError, TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=503, detail="Unable to load the selected index."
                ) from exc
            index_seconds = perf_counter() - index_start

            if answer is None and len(selected) == 1:
                check_cancelled()
                pipeline = RAGPipeline(
                    retriever=retriever,
                    llm_client=client,
                    count_tokens=counter.count,
                    budget=budget,
                )
                answer = answer_study_scope(
                    pipeline, paper_ids[0], question, on_stage=on_stage
                )
                if answer is None:
                    check_cancelled()
                    answer = pipeline.answer(
                        paper_id=paper_ids[0],
                        question=question,
                        retrieval_question=retrieval_question,
                        cited_claims=True,
                        on_stage=on_stage,
                    ).answer
            elif answer is None:
                check_cancelled()
                answer = compare_papers(
                    question=question,
                    retriever=library_retriever,
                    paper_titles=titles,
                    llm_client=client,
                    count_tokens=counter.count,
                    budget=budget,
                    top_k=max(12, len(paper_ids)),
                    cited_claims=True,
                    on_stage=on_stage,
                )
        except _RequestCancelled:
            raise
        except LLMGenerationError as exc:
            raise model_error_response(exc) from exc
        except NumericEvidenceError as exc:
            raise HTTPException(
                status_code=502,
                detail="引用的原文无法核对回答中的精确数字。",
                headers={QA_ERROR_HEADER: "numeric_evidence_unverified"},
            ) from exc
        except AnswerValidationError as exc:
            raise HTTPException(
                status_code=502,
                detail="模型回答或引用校验失败，请重试。",
                headers={QA_ERROR_HEADER: "answer_validation_failed"},
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        check_cancelled()
        qa_seconds = perf_counter() - qa_start - index_seconds
        citations = []
        for citation in answer.citations:
            chunk = citation.chunk
            page_number = chunk.section_index + 1
            pdf_url = request.url_for("get_paper_pdf", paper_id=chunk.paper_id)
            location_url = None
            if chunk.kind == "table" and (region := chunk.table_row_region):
                location = request.url_for(
                    "show_pdf_location", paper_id=chunk.paper_id
                ).include_query_params(
                    page=page_number,
                    box=",".join(
                        map(str, (region.left, region.top, region.right, region.bottom))
                    ),
                )
                if region.quad is not None:
                    location = location.include_query_params(
                        quad=",".join(
                            str(coord) for point in region.quad for coord in point
                        )
                    )
                location_url = f"{location.path}?{location.query}"
            citations.append(
                CitationResponse(
                    evidence_id=citation.evidence_id,
                    paper_id=chunk.paper_id,
                    paper_title=titles[chunk.paper_id],
                    page=chunk.section_name,
                    page_number=page_number,
                    source_url=f"{pdf_url}#page={page_number}",
                    text=chunk.text,
                    kind=chunk.kind,
                    location_url=location_url,
                    ocr=chunk.ocr,
                )
            )

        timings = {
            "index": index_seconds,
            "qa": qa_seconds,
            "total": perf_counter() - started,
        }
        result = AskResponse(
            answerable=answer.answerable,
            answer=answer.answer,
            citations=citations,
            model=model_info(config),
            claims=[
                ClaimResponse(
                    text=claim.text,
                    citations=[
                        ClaimCitationResponse(
                            evidence_id=item.evidence.evidence_id,
                            quote=item.quote,
                            precise=item.precise,
                        )
                        for item in claim.citations
                    ],
                )
                for claim in answer.claims
            ],
            missing_papers=[
                PaperReference(paper_id=paper_id, title=titles[paper_id])
                for paper_id in answer.missing_paper_ids
            ],
            paper_scope=[
                PaperReference(paper_id=record.paper_id, title=record.title)
                for record in selected
            ],
            follow_up=(
                FollowUpReference(history_id=previous.id, question=previous.question)
                if previous is not None
                else None
            ),
            resolved_question=resolved_question,
            topic=topic_ref,
            calculations=list(answer.calculations),
            comparison_note=answer.comparison_note,
        )
        check_cancelled()
        if payload.save_to_history:
            # Persist library-relative links so restoring on a different port
            # or opening another local workspace still uses its own PDF route.
            saved_citations = [
                item.model_copy(
                    update={
                        "source_url": f"{urlsplit(item.source_url).path}#page={item.page_number}"
                    }
                )
                for item in citations
            ]
            saved = result.model_copy(
                update={"citations": saved_citations, "topic": None}
            )
            search_text = "\n".join(
                [
                    payload.question,
                    resolved_question or "",
                    result.answer,
                    *(paper.title for paper in result.paper_scope),
                ]
            )
            check_cancelled()
            try:
                result.history_id, linked = history.append(
                    payload.question, saved.model_dump_json(), search_text, topic_id
                )
                if not linked:
                    result.topic = None
            except SQLiteError:
                logger.exception("Unable to save the reading history entry")
        return result, timings

    @app.post("/ask")
    def ask(payload: AskRequest, request: Request, response: Response) -> AskResponse:
        prepared = prepare_ask(payload)
        result, timings = execute_ask(payload, prepared, request)
        response.headers["Server-Timing"] = ", ".join(
            f"{name};dur={seconds * 1000:.1f}" for name, seconds in timings.items()
        )
        return result

    @app.post("/ask/stream")
    async def ask_stream(payload: AskRequest, request: Request) -> StreamingResponse:
        prepared = prepare_ask(payload)
        loop = get_running_loop()
        queue: Queue[tuple[str, dict[str, object]] | None] = Queue()
        cancel_event = Event()

        def safe_put(item: tuple[str, dict[str, object]] | None) -> None:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass

        paper_count = len(prepared.selected)
        last_stage: str | None = None
        stage_index = 0

        def emit_stage(stage: str) -> None:
            nonlocal last_stage, stage_index
            if cancel_event.is_set():
                raise _RequestCancelled()
            if paper_count > 1 and stage == "检索 1 篇论文":
                stage = f"检索 {paper_count} 篇论文"
            if stage == last_stage:
                return
            last_stage = stage
            stage_index += 1
            safe_put(("stage", {"stage": stage, "index": stage_index}))

        def worker() -> None:
            try:
                result, _timings = execute_ask(
                    payload,
                    prepared,
                    request,
                    on_stage=emit_stage,
                    cancel_event=cancel_event,
                )
                if not cancel_event.is_set():
                    safe_put(("result", result.model_dump(mode="json")))
            except _RequestCancelled:
                return
            except HTTPException as exc:
                if not cancel_event.is_set():
                    code = exc.headers.get(QA_ERROR_HEADER) if exc.headers else None
                    retry_after = (
                        valid_retry_after(exc.headers.get("Retry-After"))
                        if exc.headers
                        else None
                    )
                    safe_put(
                        (
                            "error",
                            {
                                "status": exc.status_code,
                                "code": code,
                                "detail": exc.detail,
                                "retry_after": retry_after,
                            },
                        )
                    )
            except Exception:
                logger.exception("Unhandled error in /ask/stream worker")
                if not cancel_event.is_set():
                    safe_put(
                        (
                            "error",
                            {
                                "status": 500,
                                "code": "internal_error",
                                "detail": "处理请求时发生内部错误。",
                                "retry_after": None,
                            },
                        )
                    )
            finally:
                safe_put(None)

        worker_thread = Thread(
            target=worker,
            name="paper-ask-stream",
            daemon=True,
        )
        worker_thread.start()

        async def event_stream():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await wait_for(queue.get(), timeout=0.25)
                    except TimeoutError:
                        continue
                    if item is None:
                        break
                    event_name, data = item
                    yield _sse_event(event_name, data)
            except (CancelledError, GeneratorExit):
                cancel_event.set()
                raise
            finally:
                cancel_event.set()

        return _CancellableStreamingResponse(
            event_stream(),
            on_close=cancel_event.set,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
