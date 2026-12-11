from asyncio import to_thread
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Thread

from fastapi import FastAPI

from paper_rag.api.dependencies import AppRuntime
from paper_rag.api.routers import (
    imports_router,
    model_router,
    notebooks_router,
    papers_router,
    qa_router,
    topics_router,
)
from paper_rag.api.schemas import (
    MAX_PDF_PAGES,
    MODEL_ERRORS,
    QA_ERROR_HEADER,
    TOPIC_EVIDENCE_MARKER,
    AskRequest,
    AskResponse,
    AskTraceResponse,
    BookmarkResponse,
    CitationResponse,
    ClaimCitationResponse,
    ClaimResponse,
    FollowUpReference,
    HealthzResponse,
    ImportResponse,
    ModelHealthResponse,
    ModelInfo,
    NotebookResponse,
    PaperNoteUpdate,
    PaperReference,
    PaperResponse,
    PaperUpdate,
    ReadingHistoryEntry,
    ReadingHistoryPage,
    ReadingPosition,
    TopicCreate,
    TopicEdit,
    TopicEvidenceResponse,
    TopicID,
    TopicPapers,
    TopicReference,
    TopicResponse,
    TopicSearchHit,
    TopicSearchPage,
    UploadResponse,
)
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.import_worker import run_import_worker
from paper_rag.pipeline.paper_importer import import_paper_pdf
from paper_rag.retrieval.config import RetrievalConfig
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever

__all__ = [
    "MAX_PDF_PAGES",
    "MODEL_ERRORS",
    "QA_ERROR_HEADER",
    "TOPIC_EVIDENCE_MARKER",
    "AskRequest",
    "AskResponse",
    "AskTraceResponse",
    "BookmarkResponse",
    "CitationResponse",
    "ClaimCitationResponse",
    "ClaimResponse",
    "FollowUpReference",
    "HealthzResponse",
    "ImportResponse",
    "LLMClient",
    "LLMConfig",
    "ModelHealthResponse",
    "ModelInfo",
    "NotebookResponse",
    "PaperNoteUpdate",
    "PaperReference",
    "PaperResponse",
    "PaperRetriever",
    "PaperUpdate",
    "PromptTokenCounter",
    "ReadingHistoryEntry",
    "ReadingHistoryPage",
    "ReadingPosition",
    "RetrievalConfig",
    "TextEmbedder",
    "TopicCreate",
    "TopicEdit",
    "TopicEvidenceResponse",
    "TopicID",
    "TopicPapers",
    "TopicReference",
    "TopicResponse",
    "TopicSearchHit",
    "TopicSearchPage",
    "UploadResponse",
    "app",
    "create_app",
    "import_paper_pdf",
]


def create_app(
    db_path: Path | None = None,
    index_root: Path | None = None,
    upload_root: Path | None = None,
    *,
    process_imports: bool = True,
    env_dir: Path | None = None,
) -> FastAPI:
    runtime = AppRuntime(
        db_path=db_path,
        index_root=index_root,
        upload_root=upload_root,
        env_dir=env_dir,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop: Event | None = None
        worker: Thread | None = None
        if process_imports:
            stop = Event()
            worker = Thread(
                target=run_import_worker,
                args=(runtime.jobs, runtime.import_queued_pdf, stop),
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
            runtime.close_runtime_resources()

    application = FastAPI(title="PaperPilot API", lifespan=lifespan)
    application.state.runtime = runtime

    application.include_router(model_router)
    application.include_router(imports_router)
    application.include_router(papers_router)
    application.include_router(notebooks_router)
    application.include_router(topics_router)
    application.include_router(qa_router)

    return application


app = create_app()
