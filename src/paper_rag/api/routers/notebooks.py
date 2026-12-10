from typing import Annotated

import pymupdf
from fastapi import APIRouter, HTTPException, Query, Request, Response

from paper_rag.api.dependencies import (
    AppRuntime,
    RuntimeDep,
    bookmark_response,
    citation_label,
    citation_location,
    markdown_attachment,
    markdown_quote,
    markdown_title,
    verified_pdf_data,
)
from paper_rag.api.schemas import (
    CitationResponse,
    NotebookResponse,
    PaperNoteUpdate,
    ReadingPosition,
)
from paper_rag.data.paper_library import PaperRecord
from paper_rag.data.paper_notes import PaperNote

router = APIRouter()


@router.put("/papers/{paper_id}/reading-position")
def set_reading_position(
    paper_id: str, position: ReadingPosition, runtime: RuntimeDep
) -> ReadingPosition:
    paper = runtime.get_papers([paper_id])[0]
    if position.page_number is not None:
        data = verified_pdf_data(paper)
        try:
            with runtime.import_lock, pymupdf.open(
                stream=data, filetype="pdf"
            ) as document:
                pages = document.page_count
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(
                status_code=503, detail="无法读取 PDF 页数。"
            ) from exc
        if position.page_number > pages:
            raise HTTPException(
                status_code=422, detail=f"这份 PDF 共有 {pages} 页。"
            )
    runtime.library.set_reading_position(paper_id, position.page_number)
    return position


@router.get("/papers/{paper_id}/notebook")
def read_notebook(
    paper_id: str,
    response: Response,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=40)] = 16,
    before: Annotated[int | None, Query(gt=0)] = None,
) -> NotebookResponse:
    paper = runtime.get_papers([paper_id])[0]
    note, bookmarks = runtime.notes.read_notebook(
        paper_id, limit=limit + 1, before=before
    )
    response.headers["Cache-Control"] = "no-store"
    return NotebookResponse(
        note=note,
        bookmarks=[bookmark_response(item) for item in bookmarks[:limit]],
        reading_page=paper.reading_page,
        next_before=bookmarks[limit - 1].id if len(bookmarks) > limit else None,
    )


def notebook_markdown(
    runtime: AppRuntime, paper: PaperRecord, request: Request, heading: str
) -> list[str]:
    note, bookmarks = runtime.notes.read_notebook(paper.paper_id)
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


@router.get("/papers/{paper_id}/notebook.md")
def export_notebook(
    paper_id: str, request: Request, runtime: RuntimeDep
) -> Response:
    paper = runtime.get_papers([paper_id])[0]
    return markdown_attachment(
        notebook_markdown(runtime, paper, request, "#"),
        f"paperpilot-{paper.sha256[:12]}.md",
    )


@router.put("/papers/{paper_id}/notebook")
def update_note(
    paper_id: str, payload: PaperNoteUpdate, runtime: RuntimeDep
) -> PaperNote:
    runtime.get_papers([paper_id])
    updated = runtime.notes.save_note(paper_id, payload.text, payload.version)
    if updated is None:
        raise HTTPException(status_code=409, detail="笔记已在别处更新。")
    return updated


@router.delete("/papers/{paper_id}/bookmarks/{bookmark_id}", status_code=204)
def delete_bookmark(paper_id: str, bookmark_id: int, runtime: RuntimeDep) -> None:
    runtime.get_papers([paper_id])
    runtime.notes.remove_bookmark(paper_id, bookmark_id)
