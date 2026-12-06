import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from paper_rag.data.research_topics import ensure_topic_history_schema

_HISTORY_FIELDS = """
    SELECT r.id, r.created_at, r.question, r.result_json, t.id AS topic_id, t.title AS topic_title
    FROM reading_history AS r
    LEFT JOIN research_topic_history AS h ON h.entry_id = r.id
    LEFT JOIN research_topics AS t ON t.id = h.topic_id
"""


@dataclass(frozen=True)
class ReadingRecord:
    id: int
    created_at: str
    question: str
    result_json: str
    topic_id: int | None
    topic_title: str | None


class ReadingHistory:
    """Store completed reading questions alongside the backed-up paper library."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            ensure_topic_history_schema(connection)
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

    def append(
        self, question: str, result_json: str, search_text: str, topic_id: int | None
    ) -> tuple[int, bool]:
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
            entry_id = row["id"]
            if topic_id is None:
                return entry_id, False
            linked = connection.execute(
                """
                INSERT INTO research_topic_history (entry_id, topic_id)
                SELECT ?, id FROM research_topics WHERE id = ?
                RETURNING topic_id
                """,
                (entry_id, topic_id),
            ).fetchone()
            return entry_id, linked is not None

    def list_recent(
        self, *, limit: int, before: int | None, query: str, topic_id: int | None
    ) -> list[ReadingRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                _HISTORY_FIELDS
                + """
                WHERE (? IS NULL OR r.id < ?) AND instr(r.search_text, ?) > 0
                  AND (? IS NULL OR h.topic_id = ?)
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (before, before, query.strip().casefold(), topic_id, topic_id, limit),
            ).fetchall()
        return [ReadingRecord(**dict(row)) for row in rows]

    def get(self, entry_id: int) -> ReadingRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                _HISTORY_FIELDS + " WHERE r.id = ?",
                (entry_id,),
            ).fetchone()
        return ReadingRecord(**dict(row)) if row else None
