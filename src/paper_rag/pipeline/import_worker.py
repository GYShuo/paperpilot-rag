from collections.abc import Callable
from logging import getLogger
from sqlite3 import OperationalError
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

from paper_rag.data.import_jobs import ImportJob, ImportJobs
from paper_rag.data.pdf_parser import PaperPDFError

logger = getLogger(__name__)
LEASE_SECONDS = 30.0


def run_import_worker(
    jobs: ImportJobs, import_pdf: Callable[[ImportJob], None], stop: Event
) -> None:
    """Process queued jobs and recover work whose previous worker stopped."""
    while not stop.is_set():
        try:
            token = uuid4().hex
            job = jobs.claim(token, LEASE_SECONDS)
            if job is not None:
                run_job(jobs, import_pdf, job, token)
                continue
        except OperationalError:
            logger.exception("Unable to access the paper import queue")
        stop.wait(0.5)


def run_job(
    jobs: ImportJobs,
    import_pdf: Callable[[ImportJob], None],
    job: ImportJob,
    token: str,
) -> None:
    renew_stop = Event()

    def renew() -> None:
        while not renew_stop.wait(LEASE_SECONDS / 3):
            try:
                if not jobs.renew(job.paper_id, token, LEASE_SECONDS):
                    break
            except OperationalError:
                logger.exception("Unable to renew an import lease")

    heartbeat = Thread(target=renew, name="paper-import-lease", daemon=True)
    heartbeat.start()
    started = perf_counter()
    error = None
    try:
        import_pdf(job)
    except PaperPDFError as exc:
        error = str(exc)
    except Exception:
        logger.exception("Paper import failed for %s", job.paper_id)
        error = "论文入库失败，请重试。"
    finally:
        renew_stop.set()
        heartbeat.join()
    if jobs.finish(job.paper_id, token, error=error):
        logger.info(
            "Paper %s for %s finished in %.2fs on attempt %d (%s)",
            job.kind,
            job.paper_id,
            perf_counter() - started,
            job.attempts,
            "failed" if error is not None else "ready",
        )
