import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class ReadingRecord:
    id: int
    created_at: str
    question: str
    result_json: str


class ReadingHistory:
    """Store completed reading questions alongside the backed-up paper library."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reading_history (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    search_text TEXT NOT NULL
                )
                """
            )
            yield connection

    def append(self, question: str, result_json: str, search_text: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO reading_history (created_at, question, result_json, search_text)
                VALUES (?, ?, ?, ?)
                RETURNING id
                """,
                (
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    question,
                    result_json,
                    search_text.casefold(),
                ),
            ).fetchone()
            return int(row["id"])

    def list_recent(
        self, *, limit: int, before: int | None, query: str
    ) -> list[ReadingRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, question, result_json
                FROM reading_history
                WHERE (? IS NULL OR id < ?) AND instr(search_text, ?) > 0
                ORDER BY id DESC
                LIMIT ?
                """,
                (before, before, query.strip().casefold(), limit),
            ).fetchall()
        return [ReadingRecord(**dict(row)) for row in rows]

    def get(self, entry_id: int) -> ReadingRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, created_at, question, result_json FROM reading_history WHERE id = ?",
                (entry_id,),
            ).fetchone()
        return ReadingRecord(**dict(row)) if row else None
