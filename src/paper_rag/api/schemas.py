import re
from typing import Annotated, Literal

from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from paper_rag.data.import_jobs import ImportKind, ImportStatus
from paper_rag.data.paper_notes import PaperNote
from paper_rag.generation.answer_parser import CalculationStep
from paper_rag.generation.llm_client import ModelErrorCode
from paper_rag.schemas import PageRegion

QA_ERROR_HEADER = "X-PaperPilot-Error"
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


class PaperResponse(BaseModel):
    paper_id: str
    title: str
    status: str
    created_at: str
    reading_page: int | None = Field(None, exclude_if=lambda page: page is None)
    needs_reindex: bool = False
    embedding_model: str | None = None
    active_embedding_model: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    authors: str = ""
    year: int | None = None
    page_count: int | None = None
    abstract: str = ""


class RefreshMetadataRequest(BaseModel):
    update_title: bool = True
    force_title: bool = False


class PageLocateResponse(BaseModel):
    paper_id: str
    page: int
    page_count: int
    width: float
    height: float
    strategy: Literal["box", "exact", "words", "clause", "none"]
    matches: list[PageRegion] = Field(default_factory=list)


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


class HealthzResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class ProfileSummary(BaseModel):
    id: str
    label: str
    filename: str
    model: str | None = None
    connection: Literal["loopback", "remote"] | None = None
    api_mode: Literal["openai", "mlx"] | None = None
    configured: bool
    active: bool = False
    detail: str | None = None


class RerankerPreset(BaseModel):
    id: str
    label: str


class RetrievalRuntimeInfo(BaseModel):
    embedding_model: str
    reranker_enabled: bool
    reranker_model: str
    reranker_top_n: int
    reranker_allow_fallback: bool
    reranker_presets: list[RerankerPreset]


class RuntimeConfigResponse(BaseModel):
    active_profile_id: str
    profiles: list[ProfileSummary]
    health: ModelHealthResponse
    retrieval: RetrievalRuntimeInfo


class RuntimeConfigUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    profile_id: str | None = None
    reranker_enabled: bool | None = None
    reranker_model: str | None = Field(default=None, min_length=1, max_length=200)
    reranker_top_n: int | None = Field(default=None, ge=1, le=200)
    reranker_allow_fallback: bool | None = None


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


class TraceCandidateResponse(BaseModel):
    evidence_id: str | None = None
    paper_id: str
    paper_title: str
    page_number: int
    kind: Literal["text", "table"] = "text"
    ocr: bool = False
    final_rank: int
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    initial_rank: int | None = None
    rerank_score: float | None = None
    packed: bool = False
    cited: bool = False
    preview: str


class TraceTimingsResponse(BaseModel):
    index_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class TraceTokenUsageResponse(BaseModel):
    context_tokens: int = 0
    context_budget: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class AskTraceResponse(BaseModel):
    mode: Literal["single", "comparison", "study_scope", "table_arithmetic"]
    translated_query: str | None = None
    embedding_model: str | None = None
    reranker_enabled: bool = False
    reranker_model: str | None = None
    reranker_top_n: int | None = None
    candidate_count: int = 0
    packed_count: int = 0
    timings: TraceTimingsResponse = Field(default_factory=TraceTimingsResponse)
    tokens: TraceTokenUsageResponse = Field(default_factory=TraceTokenUsageResponse)
    candidates: list[TraceCandidateResponse] = Field(default_factory=list)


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
    trace: AskTraceResponse | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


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
