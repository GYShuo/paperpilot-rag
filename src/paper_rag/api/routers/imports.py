from fastapi import APIRouter, HTTPException, UploadFile

from paper_rag.api.dependencies import RuntimeDep
from paper_rag.api.schemas import ImportResponse
from paper_rag.api.uploads import store_pdf
from paper_rag.data.import_jobs import ImportJob

router = APIRouter()


@router.get("/paper-imports", response_model=list[ImportResponse])
def list_import_jobs(runtime: RuntimeDep) -> list[ImportJob]:
    return runtime.jobs.list()


@router.get("/paper-imports/{paper_id}", response_model=ImportResponse)
def get_import(paper_id: str, runtime: RuntimeDep) -> ImportJob:
    return runtime.get_import_job(paper_id)


@router.post("/paper-imports", status_code=202, response_model=ImportResponse)
def enqueue_paper(file: UploadFile, runtime: RuntimeDep) -> ImportJob:
    stored = store_pdf(
        file, runtime.upload_root / "queued", runtime.staging_lock, stable_name=True
    )
    return runtime.jobs.enqueue(stored.paper_id, stored.filename, stored.path)


@router.post(
    "/paper-imports/{paper_id}/retry",
    status_code=202,
    response_model=ImportResponse,
)
def retry_import(paper_id: str, runtime: RuntimeDep) -> ImportJob:
    job = runtime.get_import_job(paper_id)
    if job.status == "ready":
        raise HTTPException(status_code=409, detail="这篇论文已入库。")
    runtime.jobs.retry(paper_id)
    return runtime.get_import_job(paper_id)
