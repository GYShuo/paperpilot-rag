import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Literal

ImportStatus = Literal["queued", "indexing", "ready", "failed"]
_JOB_COLUMNS = "paper_id, filename, pdf_path, status, error, attempts"


@dataclass(frozen=True)
class ImportJob:
    paper_id: str
    filename: str
    pdf_path: str
    status: ImportStatus
    error: str | None
    attempts: int


class ImportJobs:
    """Persist imports independently of the request that uploaded the PDF."""

    def __init__(self, database_path: Path):
        self.database_path = database_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_imports (
                        paper_id TEXT PRIMARY KEY NOT NULL,
                        filename TEXT NOT NULL,
                        pdf_path TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'queued',
                        error TEXT,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        worker_token TEXT,
                        lease_until REAL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                yield connection

    def enqueue(self, paper_id: str, filename: str, pdf_path: Path) -> ImportJob:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO paper_imports (paper_id, filename, pdf_path)
                VALUES (?, ?, ?) ON CONFLICT(paper_id) DO NOTHING
                """,
                (paper_id, filename, str(pdf_path.resolve())),
            )
            row = connection.execute(
                f"SELECT {_JOB_COLUMNS} FROM paper_imports WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            return ImportJob(**dict(row))

    def get(self, paper_id: str) -> ImportJob | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_JOB_COLUMNS} FROM paper_imports WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            return ImportJob(**dict(row)) if row else None

    def list(self) -> list[ImportJob]:
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_JOB_COLUMNS} FROM paper_imports ORDER BY created_at, paper_id"
            ).fetchall()
            return [ImportJob(**dict(row)) for row in rows]

    def claim(self, token: str, lease_seconds: float) -> ImportJob | None:
        now = time()
        with self._connect() as connection:
            row = connection.execute(
                f"""
                UPDATE paper_imports
                SET status = 'indexing', worker_token = ?, lease_until = ?,
                    attempts = attempts + 1, error = NULL
                WHERE paper_id = (
                    SELECT paper_id FROM paper_imports
                    WHERE status = 'queued' OR (status = 'indexing' AND lease_until <= ?)
                    ORDER BY created_at, paper_id LIMIT 1
                )
                RETURNING {_JOB_COLUMNS}
                """,
                (token, now + lease_seconds, now),
            ).fetchone()
            return ImportJob(**dict(row)) if row else None

    def renew(self, paper_id: str, token: str, lease_seconds: float) -> bool:
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE paper_imports SET lease_until = ?
                WHERE paper_id = ? AND worker_token = ? AND status = 'indexing'
                """,
                (time() + lease_seconds, paper_id, token),
            )
            return updated.rowcount == 1

    def finish(self, paper_id: str, token: str, *, error: str | None) -> bool:
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE paper_imports SET status = ?, error = ?, worker_token = NULL,
                    lease_until = NULL
                WHERE paper_id = ? AND worker_token = ? AND status = 'indexing'
                """,
                ("ready" if error is None else "failed", error, paper_id, token),
            )
            return updated.rowcount == 1

    def retry(self, paper_id: str) -> bool:
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE paper_imports SET status = 'queued', error = NULL
                WHERE paper_id = ? AND status = 'failed'
                """,
                (paper_id,),
            )
            return updated.rowcount == 1
