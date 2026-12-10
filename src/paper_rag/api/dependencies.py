import shutil
import sys
from datetime import UTC
from email.utils import format_datetime, parsedate_to_datetime
from hashlib import sha256
from html import escape
from ipaddress import ip_address
from json import dumps
from logging import getLogger
from pathlib import Path
from threading import Lock, RLock
from typing import Annotated, Any
from urllib.parse import urljoin

from fastapi import Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from paper_rag.api.runtime_profiles import (
    ProfileNotFoundError,
    load_profile_llm_config,
)
from paper_rag.api.schemas import (
    MAX_PDF_PAGES,
    MODEL_ERRORS,
    QA_ERROR_HEADER,
    BookmarkResponse,
    CitationResponse,
    ModelHealthResponse,
    ModelInfo,
    PaperResponse,
    TopicEvidenceResponse,
)
from paper_rag.data.import_jobs import ImportJob, ImportJobs
from paper_rag.data.paper_library import PaperLibrary, PaperRecord
from paper_rag.data.paper_notes import PaperNotes, SavedCitation
from paper_rag.data.reading_history import ReadingHistory
from paper_rag.data.research_topics import ResearchTopics, TopicEvidence
from paper_rag.data.storage import storage_paths
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.llm_client import LLMClient, LLMGenerationError
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.paper_importer import import_paper_pdf
from paper_rag.retrieval.config import RetrievalConfig, resolve_embed_model_name
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever, PaperRetrieverCache
from paper_rag.retrieval.reranker import CrossEncoderReranker, RerankerUnavailableError
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore

logger = getLogger(__name__)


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


def _resolve_main(name: str, default: Any) -> Any:
    api_main = sys.modules.get("paper_rag.api.main")
    if api_main is not None and hasattr(api_main, name):
        return getattr(api_main, name)
    return default


def create_retrieval_config() -> RetrievalConfig:
    config_cls = _resolve_main("RetrievalConfig", RetrievalConfig)
    return config_cls()


def paper_response(
    record: PaperRecord,
    *,
    active_embedding_model: str | None = None,
    active_max_seq_length: int | None = None,
) -> PaperResponse:
    status = record.status
    store = WindowedIndexStore(record.index_dir)
    needs_reindex = False
    embedding_model: str | None = None
    active_model_for_response: str | None = None

    if status == "ready" and not store.exists():
        status = "unavailable"
    elif status != "unavailable" and store.exists():
        config = (
            create_retrieval_config()
            if active_embedding_model is None or active_max_seq_length is None
            else None
        )
        expected_model = resolve_embed_model_name(
            active_embedding_model
            if active_embedding_model is not None
            else config.embedding_model
        )
        expected_max_seq_length = (
            active_max_seq_length
            if active_max_seq_length is not None
            else (config.embedding_max_seq_length if config is not None else None)
        )
        compat = store.check_compatibility(
            expected_model,
            expected_max_seq_length=expected_max_seq_length,
        )
        embedding_model = compat.index_model
        needs_reindex = compat.needs_reindex
        if compat.needs_reindex:
            active_model_for_response = compat.expected_model

    return PaperResponse(
        paper_id=record.paper_id,
        title=record.title,
        status=status,
        created_at=record.created_at,
        reading_page=record.reading_page,
        needs_reindex=needs_reindex,
        embedding_model=embedding_model,
        active_embedding_model=active_model_for_response,
        authors=record.authors,
        year=record.year,
        page_count=record.page_count,
        abstract=record.abstract,
    )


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


class AppRuntime:
    def __init__(
        self,
        db_path: Path | None = None,
        index_root: Path | None = None,
        upload_root: Path | None = None,
        *,
        env_dir: Path | None = None,
    ) -> None:
        paths = storage_paths()
        self.db_path = paths.database if db_path is None else db_path
        self.index_root = paths.indexes if index_root is None else index_root
        self.upload_root = paths.uploads if upload_root is None else upload_root
        self._custom_env_dir: Path | None = env_dir
        self.env_dir: Path = Path.cwd() if env_dir is None else env_dir

        self.library = PaperLibrary(self.db_path)
        self.jobs = ImportJobs(self.db_path)
        self.history = ReadingHistory(self.db_path)
        self.notes = PaperNotes(self.db_path)
        self.topics = ResearchTopics(self.db_path)

        self.config_lock = RLock()
        self._active_profile_id: str | None = None
        self._llm_override: LLMConfig | None = None
        self._reranker_override: dict[str, Any] = {}
        self._last_health: tuple[LLMConfig, ModelHealthResponse] | None = None

        self.staging_lock = Lock()
        self.import_lock = Lock()
        self.embedder_init_lock = RLock()
        self.reranker_init_lock = RLock()
        self.retriever_cache = PaperRetrieverCache(maxsize=32)
        self.token_counter_lock = Lock()
        self.token_counters: dict[str, tuple[object, PromptTokenCounter]] = {}
        self.llm_client_lock = Lock()
        self.cached_llm_client: tuple[object, LLMClient] | None = None
        self._cached_embedder: (
            tuple[object, tuple[str, str | None, int | None], TextEmbedder] | None
        ) = None
        self._cached_reranker: (
            tuple[object, tuple[str, str | None, int], CrossEncoderReranker] | None
        ) = None
        self.active_uploads_lock = Lock()
        self.active_uploads: dict[str, int] = {}

    def _resolve(self, name: str, default: Any) -> Any:
        return _resolve_main(name, default)

    @property
    def active_profile_id(self) -> str:
        with self.config_lock:
            return self._active_profile_id or "default"

    def get_llm_config(self) -> LLMConfig:
        with self.config_lock:
            if self._llm_override is not None:
                return self._llm_override
            config_cls = self._resolve("LLMConfig", LLMConfig)
            if config_cls is not LLMConfig:
                return config_cls()
            if self._custom_env_dir is not None:
                try:
                    return load_profile_llm_config(self._custom_env_dir, "default")
                except (ProfileNotFoundError, FileNotFoundError) as exc:
                    raise ValueError("LLM configuration missing.") from exc
            return config_cls()

    def get_retrieval_config(self) -> RetrievalConfig:
        with self.config_lock:
            config = create_retrieval_config()
            if self._reranker_override:
                return config.model_copy(update=dict(self._reranker_override))
            return config

    def get_cached_health(self, config: LLMConfig) -> ModelHealthResponse | None:
        with self.config_lock:
            if self._last_health is not None and self._last_health[0] == config:
                return self._last_health[1]
            return None

    def set_cached_health(
        self, config: LLMConfig, health: ModelHealthResponse
    ) -> None:
        with self.config_lock:
            self._last_health = (config, health)

    def clear_cached_health(self) -> None:
        with self.config_lock:
            self._last_health = None

    def apply_runtime_update(
        self,
        *,
        profile_id: str | None = None,
        reranker_enabled: bool | None = None,
        reranker_model: str | None = None,
        reranker_top_n: int | None = None,
        reranker_allow_fallback: bool | None = None,
    ) -> None:
        # Phase 1: Validate and resolve inputs without mutating state or holding locks.
        next_profile_id: str | None = None
        next_llm_override: LLMConfig | None = None
        if profile_id is not None:
            normalized_profile = profile_id.strip()
            if not normalized_profile:
                raise ProfileNotFoundError("未找到指定的模型配置文件。")
            if normalized_profile == "default":
                next_profile_id = None
                next_llm_override = None
            else:
                next_llm_override = load_profile_llm_config(
                    self.env_dir, normalized_profile
                )
                next_profile_id = normalized_profile

        reranker_updates: dict[str, Any] = {}
        if reranker_enabled is not None:
            reranker_updates["reranker_enabled"] = reranker_enabled
        if reranker_model is not None:
            normalized_model = reranker_model.strip()
            if not normalized_model or len(normalized_model) > 200:
                raise ValueError("Reranker 模型名称不能为空且不能超过 200 个字符。")
            reranker_updates["reranker_model"] = normalized_model
        if reranker_top_n is not None:
            if (
                isinstance(reranker_top_n, bool)
                or not isinstance(reranker_top_n, int)
                or not 1 <= reranker_top_n <= 200
            ):
                raise ValueError("reranker_top_n 必须在 1 到 200 之间。")
            reranker_updates["reranker_top_n"] = reranker_top_n
        if reranker_allow_fallback is not None:
            reranker_updates["reranker_allow_fallback"] = reranker_allow_fallback

        # Phase 2: Atomically commit validated state and invalidate stale caches.
        old_client: LLMClient | None = None
        with self.config_lock:
            if profile_id is not None:
                profile_changed = (
                    next_profile_id != self._active_profile_id
                    or next_llm_override != self._llm_override
                )
                self._active_profile_id = next_profile_id
                self._llm_override = next_llm_override
                if profile_changed:
                    self._last_health = None
                    with self.llm_client_lock:
                        if self.cached_llm_client is not None:
                            old_client = self.cached_llm_client[1]
                            self.cached_llm_client = None

            if reranker_updates:
                prev_reranker_sig = (
                    self._reranker_override.get("reranker_enabled"),
                    self._reranker_override.get("reranker_model"),
                    self._reranker_override.get("reranker_allow_fallback"),
                )
                self._reranker_override.update(reranker_updates)
                next_reranker_sig = (
                    self._reranker_override.get("reranker_enabled"),
                    self._reranker_override.get("reranker_model"),
                    self._reranker_override.get("reranker_allow_fallback"),
                )
                if next_reranker_sig != prev_reranker_sig:
                    with self.reranker_init_lock:
                        self._cached_reranker = None

        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                logger.exception("Unable to close previous LLM client")

    def _embed_config_signature(self) -> tuple[str, str | None, int | None]:
        config = self.get_retrieval_config()
        return (
            resolve_embed_model_name(config.embedding_model),
            config.embedding_query_prefix,
            config.embedding_max_seq_length,
        )

    def get_embedder(self) -> TextEmbedder:
        embedder_cls = self._resolve("TextEmbedder", TextEmbedder)
        signature = self._embed_config_signature()
        with self.embedder_init_lock:
            if self._cached_embedder is not None:
                cached_cls, cached_sig, cached_embedder = self._cached_embedder
                if cached_cls is embedder_cls and cached_sig == signature:
                    return cached_embedder
                self.retriever_cache.clear()
            embedder = embedder_cls()
            self._cached_embedder = (embedder_cls, signature, embedder)
            return embedder

    def get_reranker(
        self, config: RetrievalConfig | None = None
    ) -> CrossEncoderReranker | None:
        active_config = config if config is not None else self.get_retrieval_config()
        if not active_config.reranker_enabled:
            return None
        reranker_cls = self._resolve("CrossEncoderReranker", CrossEncoderReranker)
        signature = (
            active_config.reranker_model,
            active_config.reranker_device,
            active_config.reranker_batch_size,
        )
        with self.reranker_init_lock:
            if self._cached_reranker is not None:
                cached_cls, cached_sig, cached_reranker = self._cached_reranker
                if cached_cls is reranker_cls and cached_sig == signature:
                    return cached_reranker
            try:
                reranker = reranker_cls(
                    model_name=active_config.reranker_model,
                    device=active_config.reranker_device,
                    batch_size=active_config.reranker_batch_size,
                )
            except (RerankerUnavailableError, OSError, RuntimeError, ValueError) as exc:
                if active_config.reranker_allow_fallback:
                    logger.warning(
                        "Cross-Encoder reranker '%s' unavailable; falling back to RRF ranking: %s",
                        active_config.reranker_model,
                        exc,
                    )
                    return None
                if isinstance(exc, RerankerUnavailableError):
                    raise
                raise RerankerUnavailableError(
                    f"Unable to load Cross-Encoder reranker '{active_config.reranker_model}': {exc}"
                ) from exc
            self._cached_reranker = (reranker_cls, signature, reranker)
            return reranker

    def get_reranker_settings(
        self,
    ) -> tuple[CrossEncoderReranker | None, int, bool]:
        config = self.get_retrieval_config()
        reranker = self.get_reranker(config)
        return reranker, config.reranker_top_n, config.reranker_allow_fallback

    def get_token_counter(self, model: str) -> PromptTokenCounter:
        counter_cls = self._resolve("PromptTokenCounter", PromptTokenCounter)
        with self.token_counter_lock:
            cached = self.token_counters.get(model)
            if cached is not None and cached[0] is counter_cls:
                return cached[1]
            counter = counter_cls(model)
            self.token_counters[model] = (counter_cls, counter)
            return counter

    def get_llm_client(self, config: LLMConfig) -> LLMClient:
        client_cls = self._resolve("LLMClient", LLMClient)
        with self.llm_client_lock:
            if self.cached_llm_client is not None:
                cached_cls, current = self.cached_llm_client
                if cached_cls is client_cls and current.config == config:
                    return current
                old_client = current
            else:
                old_client = None
            client = client_cls(config)
            self.cached_llm_client = (client_cls, client)
        if old_client is not None:
            old_client.close()
        return client

    def load_paper_retriever(
        self, store: WindowedIndexStore, active_embedder: TextEmbedder
    ) -> PaperRetriever:
        retriever_cls = self._resolve("PaperRetriever", PaperRetriever)
        return retriever_cls.from_store(
            store, active_embedder, show_progress_bar=False
        )

    def import_paper_pdf(self, *args: Any, **kwargs: Any) -> Any:
        importer = self._resolve("import_paper_pdf", import_paper_pdf)
        return importer(*args, **kwargs)

    def import_queued_pdf(self, job: ImportJob) -> None:
        with self.import_lock:
            self.import_paper_pdf(
                Path(job.pdf_path),
                self.library,
                self.index_root,
                title_fallback=(
                    job.filename if job.kind == "rebuild" else Path(job.filename).stem
                ),
                max_pages=MAX_PDF_PAGES,
                expected_paper_id=job.paper_id,
                rebuild=job.kind == "rebuild",
            )
        self.retriever_cache.invalidate(job.paper_id)

    def close_runtime_resources(self) -> None:
        with self.config_lock:
            self._last_health = None
        with self.llm_client_lock:
            old_client = (
                self.cached_llm_client[1]
                if self.cached_llm_client is not None
                else None
            )
            self.cached_llm_client = None
        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                logger.exception("Unable to close cached LLM client")
        with self.token_counter_lock:
            self.token_counters.clear()
        self.retriever_cache.clear()
        with self.embedder_init_lock:
            self._cached_embedder = None
        with self.reranker_init_lock:
            self._cached_reranker = None

    def get_papers(self, paper_ids: list[str]) -> list[PaperRecord]:
        records = {record.paper_id: record for record in self.library.list_papers()}
        selected = []
        for paper_id in paper_ids:
            record = records.get(paper_id)
            if record is None:
                raise HTTPException(
                    status_code=404, detail=f"Unknown paper: {paper_id}"
                )
            selected.append(record)
        return selected

    def get_import_job(self, paper_id: str) -> ImportJob:
        job = self.jobs.get(paper_id)
        if job is None:
            raise HTTPException(status_code=404, detail="找不到该导入任务。")
        return job


def get_runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime


RuntimeDep = Annotated[AppRuntime, Depends(get_runtime)]
