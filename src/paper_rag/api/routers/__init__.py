from paper_rag.api.routers.imports import router as imports_router
from paper_rag.api.routers.model import router as model_router
from paper_rag.api.routers.notebooks import router as notebooks_router
from paper_rag.api.routers.papers import router as papers_router
from paper_rag.api.routers.qa import router as qa_router
from paper_rag.api.routers.topics import router as topics_router

__all__ = [
    "imports_router",
    "model_router",
    "notebooks_router",
    "papers_router",
    "qa_router",
    "topics_router",
]
