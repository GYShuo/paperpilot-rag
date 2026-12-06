import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class PaperNote:
    text: str = ""
    version: int = 0
    updated_at: str | None = None


@dataclass(frozen=True)
class SavedCitation:
    id: int
    question: str
    citation_json: str
    created_at: str


class PaperNotes:
    """Persist notes and immutable citation snapshots in the library database."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_notes (
                    paper_id TEXT PRIMARY KEY NOT NULL,
                    text TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_bookmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    question TEXT NOT NULL,
                    citation_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (paper_id, fingerprint)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS bookmarks_by_paper ON paper_bookmarks (paper_id, id)"
            )
            yield connection

    def read_notebook(
        self, paper_id: str, *, limit: int = -1, before: int | None = None
    ) -> tuple[PaperNote, list[SavedCitation]]:
        with self._connect() as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT text, version, updated_at FROM paper_notes WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            bookmarks = connection.execute(
                """
                SELECT id, question, citation_json, created_at FROM paper_bookmarks
                WHERE paper_id = ? AND (? IS NULL OR id < ?)
                ORDER BY id DESC LIMIT ?
                """,
                (paper_id, before, before, limit),
            ).fetchall()
        note = PaperNote(**dict(row)) if row else PaperNote()
        return note, [SavedCitation(**dict(bookmark)) for bookmark in bookmarks]

    def save_note(self, paper_id: str, text: str, version: int) -> PaperNote | None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as connection:
            if version == 0:
                row = connection.execute(
                    """
                    INSERT INTO paper_notes (paper_id, text, version, updated_at)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT (paper_id) DO NOTHING
                    RETURNING text, version, updated_at
                    """,
                    (paper_id, text, now),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    UPDATE paper_notes SET text = ?, version = version + 1, updated_at = ?
                    WHERE paper_id = ? AND version = ?
                    RETURNING text, version, updated_at
                    """,
                    (text, now, paper_id, version),
                ).fetchone()
        return PaperNote(**dict(row)) if row else None

    def save_bookmark(
        self, paper_id: str, fingerprint: str, question: str, citation_json: str
    ) -> SavedCitation:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO paper_bookmarks (paper_id, fingerprint, question, citation_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (paper_id, fingerprint) DO NOTHING
                """,
                (paper_id, fingerprint, question, citation_json, now),
            )
            row = connection.execute(
                """
                SELECT id, question, citation_json, created_at
                FROM paper_bookmarks WHERE paper_id = ? AND fingerprint = ?
                """,
                (paper_id, fingerprint),
            ).fetchone()
            return SavedCitation(**dict(row))

    def get_bookmark(self, bookmark_id: int) -> SavedCitation | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, question, citation_json, created_at
                FROM paper_bookmarks WHERE id = ?
                """,
                (bookmark_id,),
            ).fetchone()
        return SavedCitation(**dict(row)) if row else None

    def remove_bookmark(self, paper_id: str, bookmark_id: int) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM paper_bookmarks WHERE paper_id = ? AND id = ?",
                (paper_id, bookmark_id),
            )
