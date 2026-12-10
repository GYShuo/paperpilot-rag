from hashlib import file_digest
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Body,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, HTMLResponse

from paper_rag.api.dependencies import (
    RuntimeDep,
    _remove_file_and_empty_parent,
    _remove_index_dir,
    paper_response,
    verified_pdf_data,
)
from paper_rag.api.pdf_location import (
    locate_pdf_quote,
    normalize_page_scale,
    parse_page_region,
    render_pdf_location,
    render_pdf_page_png,
)
from paper_rag.api.schemas import (
    MAX_PDF_PAGES,
    ImportResponse,
    PageLocateResponse,
    PaperResponse,
    PaperUpdate,
    RefreshMetadataRequest,
    UploadResponse,
)
from paper_rag.api.uploads import store_pdf
from paper_rag.data.import_jobs import ImportJob
from paper_rag.data.pdf_parser import PaperPDFError, extract_pdf_metadata

router = APIRouter()


def _etag_matches(header_value: str | None, etag: str) -> bool:
    if not header_value:
        return False
    for part in header_value.split(","):
        candidate = part.strip()
        if not candidate:
            continue
        if candidate == "*":
            return True
        if candidate.startswith(("W/", "w/")):
            candidate = candidate[2:].strip()
        if candidate == etag:
            return True
    return False


@router.get("/papers")
def list_papers(
    runtime: RuntimeDep, include_archived: bool = False
) -> list[PaperResponse]:
    return [
        paper_response(record)
        for record in runtime.library.list_papers()
        if include_archived or record.status != "archived"
    ]


@router.get("/papers/{paper_id}")
def get_paper(paper_id: str, runtime: RuntimeDep) -> PaperResponse:
    return paper_response(runtime.get_papers([paper_id])[0])


@router.patch("/papers/{paper_id}", response_model=PaperResponse)
def update_paper(
    paper_id: str, payload: PaperUpdate, runtime: RuntimeDep
) -> PaperResponse:
    record = runtime.library.update_title(paper_id, payload.title)
    if record is None:
        raise HTTPException(status_code=404, detail="找不到该论文。")
    return paper_response(record)


@router.delete("/papers/{paper_id}", status_code=204)
def delete_paper(paper_id: str, runtime: RuntimeDep) -> None:
    with runtime.active_uploads_lock:
        uploading = runtime.active_uploads.get(paper_id, 0) > 0
    if uploading:
        raise HTTPException(
            status_code=409, detail="该论文正在导入或重建索引，请稍后再删除。"
        )
    outcome = runtime.library.delete_paper(paper_id)
    if outcome.status == "not_found":
        raise HTTPException(status_code=404, detail="找不到该论文。")
    if outcome.status == "importing":
        raise HTTPException(
            status_code=409, detail="该论文正在导入或重建索引，请稍后再删除。"
        )

    runtime.retriever_cache.invalidate(paper_id)
    record = outcome.record
    if record is not None:
        _remove_file_and_empty_parent(Path(record.pdf_path), runtime.upload_root)
        if outcome.job_pdf_path:
            _remove_file_and_empty_parent(
                Path(outcome.job_pdf_path), runtime.upload_root
            )
        _remove_index_dir(Path(record.index_dir), runtime.index_root)


@router.post("/papers/{paper_id}/archive")
def archive_paper(paper_id: str, runtime: RuntimeDep) -> PaperResponse:
    record = runtime.library.set_archived(paper_id, True)
    if record is None:
        raise HTTPException(status_code=404, detail="找不到该论文。")
    runtime.retriever_cache.invalidate(paper_id)
    return paper_response(record)


@router.post("/papers/{paper_id}/restore")
def restore_paper(paper_id: str, runtime: RuntimeDep) -> PaperResponse:
    record = runtime.library.set_archived(paper_id, False)
    if record is None:
        raise HTTPException(status_code=404, detail="找不到该论文。")
    return paper_response(record)


@router.post(
    "/papers/{paper_id}/reindex", status_code=202, response_model=ImportResponse
)
def reindex_paper(paper_id: str, runtime: RuntimeDep) -> ImportJob:
    record = runtime.get_papers([paper_id])[0]
    pdf_path = Path(record.pdf_path)
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="原文 PDF 不可用。")
    job = runtime.jobs.enqueue_rebuild(paper_id, record.title, pdf_path)
    runtime.retriever_cache.invalidate(paper_id)
    return job


@router.get(
    "/papers/{paper_id}/pdf",
    response_class=FileResponse,
    responses={200: {"content": {"application/pdf": {}}}},
)
def get_paper_pdf(paper_id: str, runtime: RuntimeDep) -> FileResponse:
    record = runtime.get_papers([paper_id])[0]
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


@router.get("/papers/{paper_id}/pdf-location", response_class=HTMLResponse)
def show_pdf_location(
    paper_id: str,
    request: Request,
    runtime: RuntimeDep,
    page: Annotated[int, Query(ge=1, le=MAX_PDF_PAGES)],
    box: Annotated[str, Query(max_length=120)],
    quad: Annotated[str | None, Query(max_length=200)] = None,
) -> HTMLResponse:
    record = runtime.get_papers([paper_id])[0]
    try:
        region = parse_page_region(box, quad)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="表格行坐标无效。") from exc
    data = verified_pdf_data(record)

    pdf_url = request.url_for("get_paper_pdf", paper_id=paper_id).path
    try:
        with runtime.import_lock:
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


@router.get(
    "/papers/{paper_id}/pages/{page_number}/image",
    responses={200: {"content": {"image/png": {}}}, 304: {}},
)
def get_paper_page_image(
    paper_id: str,
    page_number: Annotated[int, PathParam(ge=1, le=MAX_PDF_PAGES)],
    request: Request,
    runtime: RuntimeDep,
    scale: Annotated[float, Query(ge=1.0, le=3.0)] = 2.0,
) -> Response:
    record = runtime.get_papers([paper_id])[0]
    data = verified_pdf_data(record)
    scale_key = normalize_page_scale(scale)
    etag = f'"{record.sha256[:16]}-p{page_number}-s{scale_key}"'
    cache_headers = {"ETag": etag, "Cache-Control": "private, max-age=3600"}
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=cache_headers)
    try:
        png_bytes, _, _, _ = render_pdf_page_png(
            data, record.sha256, page_number, scale=scale
        )
    except IndexError as exc:
        raise HTTPException(status_code=404, detail="找不到指定的 PDF 页。") from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="无法渲染 PDF 页图。") from exc
    return Response(content=png_bytes, media_type="image/png", headers=cache_headers)


@router.get(
    "/papers/{paper_id}/pages/{page_number}/locate",
    response_model=PageLocateResponse,
)
def locate_paper_page_quote(
    paper_id: str,
    page_number: Annotated[int, PathParam(ge=1, le=MAX_PDF_PAGES)],
    runtime: RuntimeDep,
    quote: Annotated[str | None, Query(max_length=1200)] = None,
    fallback: Annotated[str | None, Query(max_length=1200)] = None,
    box: Annotated[str | None, Query(max_length=120)] = None,
    quad: Annotated[str | None, Query(max_length=200)] = None,
) -> PageLocateResponse:
    record = runtime.get_papers([paper_id])[0]
    data = verified_pdf_data(record)
    try:
        result = locate_pdf_quote(
            data,
            page_number,
            quote=quote,
            fallback_text=fallback,
            box=box,
            quad=quad,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="引文定位参数无效。") from exc
    except IndexError as exc:
        raise HTTPException(status_code=404, detail="找不到指定的 PDF 页。") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="无法解析 PDF 页内引文。") from exc
    return PageLocateResponse(
        paper_id=record.paper_id,
        page=result.page,
        page_count=result.page_count,
        width=result.width,
        height=result.height,
        strategy=result.strategy,
        matches=result.matches,
    )


@router.post("/papers/{paper_id}/refresh-metadata", response_model=PaperResponse)
def refresh_paper_metadata(
    paper_id: str,
    runtime: RuntimeDep,
    payload: Annotated[RefreshMetadataRequest | None, Body()] = None,
) -> PaperResponse:
    req = payload if payload is not None else RefreshMetadataRequest()
    record = runtime.get_papers([paper_id])[0]
    verified_pdf_data(record)
    try:
        meta = extract_pdf_metadata(
            Path(record.pdf_path),
            title_fallback=record.title,
        )
    except PaperPDFError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    updated = runtime.library.update_metadata(
        record.paper_id,
        title=meta.title,
        authors=meta.authors,
        year=meta.year,
        page_count=meta.page_count,
        abstract=meta.abstract,
        update_title=req.update_title,
        force_title=req.force_title,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="找不到该论文。")
    return paper_response(updated)


@router.post("/papers", status_code=201, responses={200: {"model": UploadResponse}})
def upload_paper(
    file: UploadFile, response: Response, runtime: RuntimeDep
) -> UploadResponse:
    with runtime.import_lock:
        stored = store_pdf(file, runtime.upload_root, runtime.staging_lock)
        with runtime.active_uploads_lock:
            runtime.active_uploads[stored.paper_id] = (
                runtime.active_uploads.get(stored.paper_id, 0) + 1
            )
        try:
            record, reused = runtime.import_paper_pdf(
                stored.path,
                runtime.library,
                runtime.index_root,
                max_pages=MAX_PDF_PAGES,
            )
        except PaperPDFError as exc:
            if stored.created:
                stored.path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            with runtime.active_uploads_lock:
                remaining = runtime.active_uploads.get(stored.paper_id, 0) - 1
                if remaining <= 0:
                    runtime.active_uploads.pop(stored.paper_id, None)
                else:
                    runtime.active_uploads[stored.paper_id] = remaining

    if not reused:
        runtime.retriever_cache.invalidate(record.paper_id)
    if reused:
        response.status_code = 200
    return UploadResponse(paper=paper_response(record), reused_index=reused)
