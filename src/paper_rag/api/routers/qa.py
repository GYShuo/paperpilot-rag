from asyncio import CancelledError, Queue, get_running_loop, wait_for
from dataclasses import dataclass
from logging import getLogger
from sqlite3 import Error as SQLiteError
from threading import Event, Thread
from time import perf_counter
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from paper_rag.api.dependencies import (
    AppRuntime,
    RuntimeDep,
    _CancellableStreamingResponse,
    _RequestCancelled,
    _sse_event,
    bookmark_response,
    model_error_response,
    model_info,
    paper_response,
    valid_retry_after,
)
from paper_rag.api.schemas import (
    QA_ERROR_HEADER,
    AskRequest,
    AskResponse,
    BookmarkResponse,
    CitationResponse,
    ClaimCitationResponse,
    ClaimResponse,
    FollowUpReference,
    PaperReference,
    ReadingHistoryEntry,
    ReadingHistoryPage,
    TopicReference,
)
from paper_rag.data.paper_library import PaperRecord
from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    NumericEvidenceError,
)
from paper_rag.generation.comparison_arithmetic import requested_arithmetic
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.follow_up import resolve_follow_up
from paper_rag.generation.llm_client import LLMGenerationError
from paper_rag.generation.prompt_builder import numbered_table_references
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.paper_comparison import compare_papers
from paper_rag.pipeline.question_scope import exact_title_focus
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.pipeline.study_scope import answer_study_scope
from paper_rag.pipeline.table_arithmetic import answer_table_arithmetic
from paper_rag.retrieval.library_retriever import load_library_retriever
from paper_rag.retrieval.reranker import RerankerUnavailableError
from paper_rag.retrieval.windowed_index_store import (
    IndexModelMismatchError,
    WindowedIndexStore,
)

logger = getLogger(__name__)
router = APIRouter()


@router.post("/reading-history/{entry_id}/bookmarks/{evidence_id}")
def bookmark_citation(
    entry_id: int, evidence_id: str, runtime: RuntimeDep
) -> BookmarkResponse:
    entry = runtime.history.get(entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="找不到这条阅读记录。")
    result = AskResponse.model_validate_json(entry.result_json)
    citation = next(
        (item for item in result.citations if item.evidence_id == evidence_id), None
    )
    if citation is None:
        raise HTTPException(status_code=404, detail="这条阅读记录没有该引用。")
    runtime.get_papers([citation.paper_id])
    return bookmark_response(
        runtime.notes.save_bookmark(
            citation.paper_id,
            _citation_fingerprint(citation),
            entry.question,
            citation.model_dump_json(),
        )
    )


def _citation_fingerprint(citation: CitationResponse) -> str:
    from paper_rag.api.dependencies import citation_fingerprint

    return citation_fingerprint(citation)


@router.get("/reading-history")
def list_reading_history(
    response: Response,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=40)] = 12,
    before: Annotated[int | None, Query(gt=0)] = None,
    q: Annotated[str, Query(max_length=120)] = "",
    topic_id: Annotated[int | None, Query(gt=0, le=2**63 - 1)] = None,
) -> ReadingHistoryPage:
    if topic_id is not None and runtime.topics.get(topic_id) is None:
        raise HTTPException(status_code=404, detail="找不到这个研究专题。")
    records = runtime.history.list_recent(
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
                    if record.topic_id is not None and record.topic_title is not None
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


def prepare_ask(runtime: AppRuntime, payload: AskRequest) -> _PreparedAsk:
    paper_ids = list(dict.fromkeys(payload.paper_ids))
    topic_id = payload.topic_id
    topic_ref = None
    previous = None
    previous_result = None
    if payload.follow_up_to is not None:
        previous = runtime.history.get(payload.follow_up_to)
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
        stored = runtime.topics.get(topic_id)
        if stored is None:
            raise HTTPException(status_code=404, detail="找不到这个研究专题。")
        topic, member_ids = stored
        if not set(paper_ids).issubset(member_ids):
            raise HTTPException(
                status_code=409, detail="请从当前专题选择论文，或退出专题后提问。"
            )
        topic_ref = TopicReference(id=topic.id, title=topic.title)
    selected = runtime.get_papers(paper_ids)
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
        config = runtime.get_llm_config()
        counter = runtime.get_token_counter(config.model)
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
    runtime: AppRuntime,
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
    client = runtime.get_llm_client(config)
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
                embedder = runtime.get_embedder()
                if len(selected) == 1:
                    check_cancelled()
                    retriever = runtime.retriever_cache.get_or_load(
                        selected[0].paper_id,
                        selected[0].index_dir,
                        embedder,
                        loader=runtime.load_paper_retriever,
                    )
                else:
                    check_cancelled()
                    library_retriever, titles = load_library_retriever(
                        runtime.library, embedder, paper_ids
                    )
        except IndexModelMismatchError as exc:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"当前配置的向量模型与论文索引不匹配"
                    f"（{exc.index_model or '未知'} -> {exc.expected_model}），"
                    "需重建索引后再提问。"
                ),
                headers={QA_ERROR_HEADER: "index_model_mismatch"},
            ) from exc
        except (OSError, EOFError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=503, detail="Unable to load the selected index."
            ) from exc
        index_seconds = perf_counter() - index_start

        if answer is None:
            check_cancelled()
            reranker, rerank_top_n, reranker_allow_fallback = (
                runtime.get_reranker_settings()
            )
            rerank_kwargs: dict[str, object] = {}
            if reranker is not None:
                rerank_kwargs["reranker"] = reranker
                rerank_kwargs["rerank_top_n"] = rerank_top_n
                rerank_kwargs["reranker_allow_fallback"] = reranker_allow_fallback
        if answer is None and len(selected) == 1:
            check_cancelled()
            pipeline = RAGPipeline(
                retriever=retriever,
                llm_client=client,
                count_tokens=counter.count,
                budget=budget,
                **rerank_kwargs,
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
                **rerank_kwargs,
            )
    except _RequestCancelled:
        raise
    except RerankerUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="重排模型不可用，请检查 Reranker 配置或本地缓存。",
            headers={QA_ERROR_HEADER: "reranker_unavailable"},
        ) from exc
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
            result.history_id, linked = runtime.history.append(
                payload.question, saved.model_dump_json(), search_text, topic_id
            )
            if not linked:
                result.topic = None
        except SQLiteError:
            logger.exception("Unable to save the reading history entry")
    return result, timings


@router.post("/ask")
def ask(
    payload: AskRequest, request: Request, response: Response, runtime: RuntimeDep
) -> AskResponse:
    prepared = prepare_ask(runtime, payload)
    result, timings = execute_ask(runtime, payload, prepared, request)
    response.headers["Server-Timing"] = ", ".join(
        f"{name};dur={seconds * 1000:.1f}" for name, seconds in timings.items()
    )
    return result


@router.post("/ask/stream")
async def ask_stream(
    payload: AskRequest, request: Request, runtime: RuntimeDep
) -> StreamingResponse:
    prepared = prepare_ask(runtime, payload)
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
                runtime,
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
