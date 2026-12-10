import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from html import unescape
from pathlib import Path
from typing import Literal

from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import PaperDocument

_PAPER_QUERY = """
    SELECT papers.*, paper_reading_positions.page_number AS reading_page
    FROM papers LEFT JOIN paper_reading_positions USING (paper_id)
"""


@dataclass(frozen=True)
class PaperRecord:
    paper_id: str
    title: str
    sha256: str
    pdf_path: str
    index_dir: str
    status: str
    created_at: str
    reading_page: int | None = None
    authors: str = ""
    year: int | None = None
    page_count: int | None = None
    abstract: str = ""
    title_customized: bool = False


@dataclass(frozen=True)
class DeletePaperResult:
    status: Literal["deleted", "not_found", "importing"]
    record: PaperRecord | None = None
    job_pdf_path: str | None = None


class PaperLibrary:
    """Persist the source PDF and index locations for registered papers."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS papers (
                        paper_id TEXT PRIMARY KEY NOT NULL,
                        title TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        pdf_path TEXT NOT NULL,
                        index_dir TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        authors TEXT NOT NULL DEFAULT '',
                        year INTEGER,
                        page_count INTEGER,
                        abstract TEXT NOT NULL DEFAULT '',
                        title_customized INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                existing_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(papers)").fetchall()
                }
                for column_name, statement in (
                    (
                        "authors",
                        "ALTER TABLE papers ADD COLUMN authors TEXT NOT NULL DEFAULT ''",
                    ),
                    ("year", "ALTER TABLE papers ADD COLUMN year INTEGER"),
                    ("page_count", "ALTER TABLE papers ADD COLUMN page_count INTEGER"),
                    (
                        "abstract",
                        "ALTER TABLE papers ADD COLUMN abstract TEXT NOT NULL DEFAULT ''",
                    ),
                    (
                        "title_customized",
                        "ALTER TABLE papers ADD COLUMN title_customized INTEGER NOT NULL DEFAULT 0",
                    ),
                ):
                    if column_name not in existing_columns:
                        connection.execute(statement)
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS paper_reading_positions (
                        paper_id TEXT PRIMARY KEY NOT NULL REFERENCES papers (paper_id),
                        page_number INTEGER NOT NULL CHECK (page_number >= 1)
                    )
                    """
                )
                yield connection

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PaperRecord:
        data = dict(row)
        data["authors"] = data.get("authors") or ""
        data["abstract"] = data.get("abstract") or ""
        data["title_customized"] = bool(data.get("title_customized", 0))
        return PaperRecord(**data)

    @classmethod
    def _get_paper(
        cls, connection: sqlite3.Connection, paper_id: str
    ) -> PaperRecord | None:
        row = connection.execute(
            _PAPER_QUERY + " WHERE papers.paper_id = ?", (paper_id,)
        ).fetchone()
        return cls._row_to_record(row) if row else None

    def register_indexed_paper(
        self,
        paper: PaperDocument,
        pdf_path: Path,
        index_dir: Path,
        *,
        preserve_title: bool = False,
    ) -> PaperRecord:
        """Register a matching source PDF and its completed V2 index."""
        pdf_path = pdf_path.resolve()
        index_dir = index_dir.resolve()

        with pdf_path.open("rb") as pdf_file:
            fingerprint = file_digest(pdf_file, "sha256").hexdigest()
        if paper.paper_id != f"pdf-{fingerprint}":
            raise ValueError("The PDF fingerprint does not match the paper JSONL.")

        store = WindowedIndexStore(index_dir)
        chunks, _, _, _ = store.load(show_progress_bar=False)
        indexed_sources = {(chunk.paper_id, chunk.split) for chunk in chunks}
        if indexed_sources != {(paper.paper_id, paper.split)}:
            raise ValueError("The index must contain only the selected PDF paper.")

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO papers (
                    paper_id, title, sha256, pdf_path, index_dir, status,
                    authors, year, page_count, abstract
                )
                VALUES (?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    title = CASE
                        WHEN ? OR papers.title_customized = 1 THEN papers.title
                        ELSE excluded.title
                    END,
                    pdf_path = excluded.pdf_path,
                    index_dir = excluded.index_dir,
                    authors = excluded.authors,
                    year = excluded.year,
                    page_count = excluded.page_count,
                    abstract = excluded.abstract,
                    status = CASE WHEN papers.status = 'archived' THEN 'archived' ELSE excluded.status END
                """,
                (
                    paper.paper_id,
                    unescape(paper.title),
                    fingerprint,
                    str(pdf_path),
                    str(index_dir),
                    paper.authors,
                    paper.year,
                    paper.page_count,
                    paper.abstract,
                    1 if preserve_title else 0,
                ),
            )
            record = self._get_paper(connection, paper.paper_id)
            if record is None:
                raise RuntimeError("The registered paper could not be read back.")
            return record

    def list_papers(self) -> list[PaperRecord]:
        """List registered papers in registration order."""
        with self._connect() as connection:
            rows = connection.execute(
                _PAPER_QUERY + " ORDER BY papers.created_at, papers.paper_id"
            ).fetchall()
            return [self._row_to_record(row) for row in rows]

    def set_archived(self, paper_id: str, archived: bool) -> PaperRecord | None:
        """Hide a paper from question answering while preserving existing sources."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE papers SET status = ? WHERE paper_id = ?",
                ("archived" if archived else "ready", paper_id),
            )
            return self._get_paper(connection, paper_id)

    def update_title(self, paper_id: str, title: str) -> PaperRecord | None:
        """Update a paper's display title regardless of status."""
        normalized = title.strip()
        if not normalized:
            raise ValueError("Title cannot be empty.")
        with self._connect() as connection:
            connection.execute(
                "UPDATE papers SET title = ?, title_customized = 1 WHERE paper_id = ?",
                (normalized, paper_id),
            )
            return self._get_paper(connection, paper_id)

    def update_metadata(
        self,
        paper_id: str,
        *,
        title: str,
        authors: str,
        year: int | None,
        page_count: int | None,
        abstract: str,
        update_title: bool = True,
        force_title: bool = False,
    ) -> PaperRecord | None:
        """Update extracted paper metadata while respecting customized titles unless forced."""
        normalized_title = unescape(title).strip()
        should_apply_title = bool(update_title and normalized_title)
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE papers
                SET authors = ?,
                    year = ?,
                    page_count = ?,
                    abstract = ?,
                    title = CASE
                        WHEN ? AND (? OR title_customized = 0) THEN ?
                        ELSE title
                    END,
                    title_customized = CASE
                        WHEN ? AND ? THEN 0
                        ELSE title_customized
                    END
                WHERE paper_id = ?
                """,
                (
                    authors,
                    year,
                    page_count,
                    abstract,
                    1 if should_apply_title else 0,
                    1 if force_title else 0,
                    normalized_title,
                    1 if should_apply_title else 0,
                    1 if force_title else 0,
                    paper_id,
                ),
            )
            return self._get_paper(connection, paper_id)

    def delete_paper(self, paper_id: str) -> DeletePaperResult:
        """Atomically delete a paper unless an import or rebuild is active."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing_tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            record = (
                self._get_paper(connection, paper_id)
                if "papers" in existing_tables
                else None
            )
            if record is None:
                connection.rollback()
                return DeletePaperResult(status="not_found")

            job_pdf_path: str | None = None
            if "paper_imports" in existing_tables:
                job_row = connection.execute(
                    "SELECT status, pdf_path FROM paper_imports WHERE paper_id = ?",
                    (paper_id,),
                ).fetchone()
                if job_row is not None:
                    if job_row["status"] in ("queued", "indexing"):
                        connection.rollback()
                        return DeletePaperResult(
                            status="importing",
                            record=record,
                            job_pdf_path=job_row["pdf_path"],
                        )
                    job_pdf_path = job_row["pdf_path"]

            if "paper_reading_positions" in existing_tables:
                connection.execute(
                    "DELETE FROM paper_reading_positions WHERE paper_id = ?",
                    (paper_id,),
                )
            if "research_topic_papers" in existing_tables:
                connection.execute(
                    "DELETE FROM research_topic_papers WHERE paper_id = ?",
                    (paper_id,),
                )
            if "paper_notes" in existing_tables:
                connection.execute(
                    "DELETE FROM paper_notes WHERE paper_id = ?",
                    (paper_id,),
                )
            if "paper_bookmarks" in existing_tables:
                connection.execute(
                    "DELETE FROM paper_bookmarks WHERE paper_id = ?",
                    (paper_id,),
                )
            if "paper_imports" in existing_tables:
                connection.execute(
                    "DELETE FROM paper_imports WHERE paper_id = ?",
                    (paper_id,),
                )
            if "papers" in existing_tables:
                connection.execute(
                    "DELETE FROM papers WHERE paper_id = ?",
                    (paper_id,),
                )

            return DeletePaperResult(
                status="deleted",
                record=record,
                job_pdf_path=job_pdf_path,
            )

    def set_reading_position(self, paper_id: str, page_number: int | None) -> None:
        with self._connect() as connection:
            if page_number is None:
                connection.execute(
                    "DELETE FROM paper_reading_positions WHERE paper_id = ?",
                    (paper_id,),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO paper_reading_positions (paper_id, page_number)
                    VALUES (?, ?)
                    ON CONFLICT (paper_id) DO UPDATE SET page_number = excluded.page_number
                    """,
                    (paper_id, page_number),
                )
