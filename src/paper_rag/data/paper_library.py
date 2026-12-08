import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from html import unescape
from pathlib import Path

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
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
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
    def _get_paper(connection: sqlite3.Connection, paper_id: str) -> PaperRecord | None:
        row = connection.execute(
            _PAPER_QUERY + " WHERE papers.paper_id = ?", (paper_id,)
        ).fetchone()
        return PaperRecord(**dict(row)) if row else None

    def register_indexed_paper(
        self,
        paper: PaperDocument,
        pdf_path: Path,
        index_dir: Path,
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
                INSERT INTO papers (paper_id, title, sha256, pdf_path, index_dir, status)
                VALUES (?, ?, ?, ?, ?, 'ready')
                ON CONFLICT(paper_id) DO UPDATE SET
                    title = excluded.title,
                    pdf_path = excluded.pdf_path,
                    index_dir = excluded.index_dir,
                    status = CASE WHEN papers.status = 'archived' THEN 'archived' ELSE excluded.status END
                """,
                (
                    paper.paper_id,
                    unescape(paper.title),
                    fingerprint,
                    str(pdf_path),
                    str(index_dir),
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
            return [PaperRecord(**dict(row)) for row in rows]

    def set_archived(self, paper_id: str, archived: bool) -> PaperRecord | None:
        """Hide a paper from question answering while preserving existing sources."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE papers SET status = ? WHERE paper_id = ?",
                ("archived" if archived else "ready", paper_id),
            )
            return self._get_paper(connection, paper_id)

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
