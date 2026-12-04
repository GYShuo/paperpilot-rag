from paper_rag.data.import_jobs import ImportJobs


def test_expired_import_lease_can_be_claimed_after_restart(tmp_path):
    database = tmp_path / "catalog.db"
    initial = ImportJobs(database)
    job = initial.enqueue("pdf-a", "paper.pdf", tmp_path / "source.pdf")
    assert job.status == "queued"
    assert initial.claim("stopped-worker", lease_seconds=0).attempts == 1

    restarted = ImportJobs(database)
    reclaimed = restarted.claim("new-worker", lease_seconds=30)
    assert reclaimed.attempts == 2
    assert restarted.claim("third-worker", lease_seconds=30) is None
    assert not initial.finish("pdf-a", "stopped-worker", error="late failure")
    assert restarted.renew("pdf-a", "new-worker", lease_seconds=30)
    assert restarted.finish("pdf-a", "new-worker", error=None)
    assert restarted.get("pdf-a").status == "ready"


import sqlite3
from contextlib import closing


def test_old_import_jobs_default_to_import_kind(tmp_path):
    database = tmp_path / "catalog.db"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE paper_imports (
                paper_id TEXT PRIMARY KEY, filename TEXT, pdf_path TEXT,
                status TEXT, error TEXT, attempts INTEGER, worker_token TEXT,
                lease_until REAL, created_at TEXT
            )
            """
        )
        connection.execute(
            "INSERT INTO paper_imports VALUES ('pdf-1', 'paper.pdf', 'source.pdf', 'queued', NULL, 0, NULL, NULL, '2026-12-04')"
        )
    assert ImportJobs(database).get("pdf-1").kind == "import"
