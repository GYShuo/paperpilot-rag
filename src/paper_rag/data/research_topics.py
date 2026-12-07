import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from unicodedata import normalize

from paper_rag.data.paper_notes import ensure_notebook_schema


@dataclass(frozen=True)
class ResearchTopic:
    id: int
    title: str
    text: str
    version: int


@dataclass(frozen=True)
class TopicListItem:
    id: int
    title: str
    paper_count: int


@dataclass(frozen=True)
class TopicEvidence:
    number: int
    question: str
    citation_json: str


@dataclass(frozen=True)
class TopicSearchMatch:
    kind: Literal["summary", "note", "bookmark", "summary_evidence"]
    paper_id: str | None
    title: str
    snippet: str
    matched_question: bool
    citation_json: str | None
    number: int | None


def _search_text(value: str) -> str:
    return normalize("NFKC", value).casefold()


def _search_snippet(text: str, terms: list[str]) -> str:
    text = " ".join(text.split())
    searchable = _search_text(text)
    first = min(searchable.index(term) for term in terms)
    start = max(0, min(first, len(text)) - 50)
    if start and text[start - 1 : start + 1].isascii():
        word_end = text.find(" ", start, min(len(text), start + 15))
        if word_end != -1:
            start = word_end + 1
    end = min(len(text), start + 200)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


def ensure_topic_history_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS research_topics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            text TEXT NOT NULL DEFAULT '',
            version INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS research_topic_history (
            entry_id INTEGER PRIMARY KEY,
            topic_id INTEGER NOT NULL REFERENCES research_topics (id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS history_by_topic ON research_topic_history (topic_id, entry_id)"
    )


class ResearchTopics:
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
                CREATE TABLE IF NOT EXISTS research_topic_papers (
                    topic_id INTEGER NOT NULL REFERENCES research_topics (id) ON DELETE CASCADE,
                    paper_id TEXT NOT NULL,
                    PRIMARY KEY (topic_id, paper_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS research_topic_evidence (
                    topic_id INTEGER NOT NULL REFERENCES research_topics (id) ON DELETE CASCADE,
                    number INTEGER NOT NULL,
                    paper_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    question TEXT NOT NULL,
                    citation_json TEXT NOT NULL,
                    PRIMARY KEY (topic_id, number),
                    UNIQUE (topic_id, paper_id, fingerprint)
                )
                """
            )
            yield connection

    def list_topics(self) -> list[TopicListItem]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT t.id, t.title, COUNT(p.paper_id) AS paper_count
                FROM research_topics AS t
                LEFT JOIN research_topic_papers AS p ON p.topic_id = t.id
                GROUP BY t.id ORDER BY t.id DESC
                """
            ).fetchall()
        return [TopicListItem(**dict(row)) for row in rows]

    def get(self, topic_id: int) -> tuple[ResearchTopic, list[str]] | None:
        with self._connect() as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT id, title, text, version FROM research_topics WHERE id = ?",
                (topic_id,),
            ).fetchone()
            if row is None:
                return None
            papers = connection.execute(
                "SELECT paper_id FROM research_topic_papers WHERE topic_id = ?",
                (topic_id,),
            ).fetchall()
        return ResearchTopic(**dict(row)), [paper["paper_id"] for paper in papers]

    def create(self, title: str) -> ResearchTopic:
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO research_topics (title) VALUES (?)
                RETURNING id, title, text, version
                """,
                (title,),
            ).fetchone()
        return ResearchTopic(**dict(row))

    def update(
        self, topic_id: int, title: str, text: str, version: int
    ) -> ResearchTopic | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE research_topics SET title = ?, text = ?, version = version + 1
                WHERE id = ? AND version = ? RETURNING id, title, text, version
                """,
                (title, text, topic_id, version),
            ).fetchone()
        return ResearchTopic(**dict(row)) if row else None

    def add_papers(self, topic_id: int, paper_ids: list[str]) -> bool:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM research_topics WHERE id = ?", (topic_id,)
                ).fetchone()
                is None
            ):
                return False
            connection.executemany(
                """
                INSERT INTO research_topic_papers (topic_id, paper_id)
                VALUES (?, ?) ON CONFLICT (topic_id, paper_id) DO NOTHING
                """,
                [(topic_id, paper_id) for paper_id in paper_ids],
            )
        return True

    def remove_paper(self, topic_id: int, paper_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM research_topic_papers WHERE topic_id = ? AND paper_id = ?",
                (topic_id, paper_id),
            )

    def list_evidence(self, topic_id: int) -> list[TopicEvidence]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT number, question, citation_json
                FROM research_topic_evidence WHERE topic_id = ? ORDER BY number
                """,
                (topic_id,),
            ).fetchall()
        return [TopicEvidence(**dict(row)) for row in rows]

    def search(
        self, topic_id: int, query: str, *, limit: int, offset: int
    ) -> list[TopicSearchMatch]:
        terms = _search_text(query).split()
        if not terms:
            return []

        def matches(value: str) -> bool:
            normalized = _search_text(value)
            return all(term in normalized for term in terms)

        with self._connect() as connection:
            ensure_notebook_schema(connection)
            connection.create_function("topic_matches", 1, matches, deterministic=True)
            rows = connection.execute(
                """
                WITH attached AS (
                    SELECT e.*
                    FROM research_topic_evidence AS e JOIN research_topics AS t ON t.id = e.topic_id
                    WHERE e.topic_id = :topic
                      AND instr(t.text, '〔证据 ' || e.number || '〕') > 0
                ),
                matches(kind, priority, ordered_id, paper_id, title, body, question, citation_json, number) AS (
                    SELECT 'summary', 0, id, NULL, title, text, '', NULL, NULL
                    FROM research_topics WHERE id = :topic
                    UNION ALL
                    SELECT 'note', 1, n.rowid, p.paper_id, p.title, n.text, '', NULL, NULL
                    FROM research_topic_papers AS m
                    JOIN paper_notes AS n ON n.paper_id = m.paper_id
                    JOIN papers AS p ON p.paper_id = m.paper_id WHERE m.topic_id = :topic
                    UNION ALL
                    SELECT 'summary_evidence', 2, -number, paper_id,
                           json_extract(citation_json, '$.paper_title'),
                           json_extract(citation_json, '$.text'), question, citation_json, number
                    FROM attached
                    UNION ALL
                    SELECT 'bookmark', 3, b.id, b.paper_id,
                           json_extract(b.citation_json, '$.paper_title'),
                           json_extract(b.citation_json, '$.text'), b.question, b.citation_json, NULL
                    FROM research_topic_papers AS m
                    JOIN paper_bookmarks AS b ON b.paper_id = m.paper_id
                    WHERE m.topic_id = :topic AND NOT EXISTS (
                        SELECT 1 FROM attached AS e
                        WHERE e.paper_id = b.paper_id AND e.fingerprint = b.fingerprint
                    )
                )
                SELECT kind, paper_id, title, body, question, citation_json, number
                FROM matches
                WHERE topic_matches(body) OR topic_matches(question)
                ORDER BY priority, ordered_id DESC
                LIMIT :limit OFFSET :offset
                """,
                {"topic": topic_id, "limit": limit, "offset": offset},
            ).fetchall()

        results = []
        for row in rows:
            matched_question = not matches(row["body"])
            text = row["question"] if matched_question else row["body"]
            results.append(
                TopicSearchMatch(
                    kind=row["kind"],
                    paper_id=row["paper_id"],
                    title=row["title"],
                    snippet=_search_snippet(text, terms),
                    matched_question=matched_question,
                    citation_json=row["citation_json"],
                    number=row["number"],
                )
            )
        return results

    def capture_evidence(
        self,
        topic_id: int,
        paper_id: str,
        fingerprint: str,
        *,
        question: str,
        citation_json: str,
    ) -> TopicEvidence | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            member = connection.execute(
                "SELECT 1 FROM research_topic_papers WHERE topic_id = ? AND paper_id = ?",
                (topic_id, paper_id),
            ).fetchone()
            if not member:
                return None
            connection.execute(
                """
                INSERT INTO research_topic_evidence
                    (topic_id, number, paper_id, fingerprint, question, citation_json)
                SELECT ?, COALESCE(MAX(number), 0) + 1, ?, ?, ?, ?
                FROM research_topic_evidence WHERE topic_id = ?
                ON CONFLICT (topic_id, paper_id, fingerprint) DO NOTHING
                """,
                (topic_id, paper_id, fingerprint, question, citation_json, topic_id),
            )
            row = connection.execute(
                """
                SELECT number, question, citation_json FROM research_topic_evidence
                WHERE topic_id = ? AND paper_id = ? AND fingerprint = ?
                """,
                (topic_id, paper_id, fingerprint),
            ).fetchone()
        return TopicEvidence(**dict(row))

    def delete(self, topic_id: int) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM research_topics WHERE id = ?", (topic_id,)
            )
        return result.rowcount == 1
