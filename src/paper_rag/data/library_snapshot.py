import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from paper_rag.data.storage import DATABASE_NAME

_PAPER_ID = re.compile(r"pdf-[a-f0-9]{64}")
_INDEX_FILES = ("chunks.jsonl", "windows.jsonl", "embeddings.npy", "manifest.json")
_BACKUP_MANIFEST = "backup.json"


@contextmanager
def _new_directory(destination: Path) -> Iterator[Path]:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".paperpilot-", dir=destination.parent) as folder:
        staging = Path(folder) / "data"
        staging.mkdir()
        yield staging
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}")
        staging.rename(destination)


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _database_copy(source: Path, destination: Path) -> None:
    with (
        closing(
            sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db,
        closing(sqlite3.connect(destination)) as target,
    ):
        db.backup(target)


def _rows(connection: sqlite3.Connection, table: str) -> list[sqlite3.Row]:
    table_exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return (
        connection.execute(f"SELECT * FROM {table}").fetchall() if table_exists else []
    )


def backup_library(database: Path, destination: Path) -> dict[str, int]:
    """Copy a snapshot of the catalog and the exact files it points to."""
    with _new_directory(destination) as staging:
        _database_copy(database, staging / DATABASE_NAME)
        files: dict[str, str] = {}

        def copy_pdf(paper_id: str, source: Path) -> str:
            if not _PAPER_ID.fullmatch(paper_id):
                raise ValueError(f"Invalid paper fingerprint: {paper_id}")
            relative = f"pdfs/{paper_id}.pdf"
            if relative not in files:
                path = staging / relative
                path.parent.mkdir(exist_ok=True)
                copyfile(source, path)
                checksum = _digest(path)
                if checksum != paper_id.removeprefix("pdf-"):
                    raise ValueError(f"Source PDF changed since ingestion: {paper_id}")
                files[relative] = checksum
            return relative

        index_count = 0
        with closing(sqlite3.connect(staging / DATABASE_NAME)) as db, db:
            db.row_factory = sqlite3.Row
            papers = _rows(db, "papers")
            jobs = _rows(db, "paper_imports")
            for paper in papers:
                paper_id = paper["paper_id"]
                source = copy_pdf(paper_id, Path(paper["pdf_path"]))
                index = Path(paper["index_dir"])
                target = f"indexes/{paper_id}"
                if all((index / name).is_file() for name in _INDEX_FILES):
                    (staging / target).mkdir(parents=True, exist_ok=True)
                    for name in (*_INDEX_FILES, "build_config.json"):
                        if (index / name).is_file():
                            relative = f"{target}/{name}"
                            copyfile(index / name, staging / relative)
                            files[relative] = _digest(staging / relative)
                    index_count += 1
                db.execute(
                    "UPDATE papers SET pdf_path = ?, index_dir = ? WHERE paper_id = ?",
                    (source, target, paper_id),
                )
            for job in jobs:
                paper_id = job["paper_id"]
                source = copy_pdf(paper_id, Path(job["pdf_path"]))
                db.execute(
                    """
                    UPDATE paper_imports SET pdf_path = ?, worker_token = NULL,
                        lease_until = NULL,
                        status = CASE WHEN status = 'indexing' THEN 'queued' ELSE status END
                    WHERE paper_id = ?
                    """,
                    (source, paper_id),
                )
        files[DATABASE_NAME] = _digest(staging / DATABASE_NAME)
        summary = {"papers": len(papers), "indexes": index_count, "jobs": len(jobs)}
        (staging / _BACKUP_MANIFEST).write_text(
            json.dumps({"version": 1, "summary": summary, "files": files}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    return summary


def restore_library(bundle: Path, destination: Path) -> dict[str, int]:
    """Verify a backup and unpack it into a new standalone data directory."""
    root = bundle.resolve()
    manifest = json.loads((root / _BACKUP_MANIFEST).read_text(encoding="utf-8"))
    files = manifest["files"]
    if manifest["version"] != 1 or DATABASE_NAME not in files:
        raise ValueError("Unsupported or incomplete library backup.")

    with _new_directory(destination) as staging:
        for relative, checksum in files.items():
            path = Path(relative)
            source = (root / path).resolve()
            if (
                path.is_absolute()
                or ".." in path.parts
                or not source.is_relative_to(root)
                or not source.is_file()
            ):
                raise ValueError(f"Invalid backup file: {relative}")
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
            if _digest(target) != checksum:
                raise ValueError(f"Backup file checksum mismatch: {relative}")

        with closing(sqlite3.connect(staging / DATABASE_NAME)) as db, db:
            db.row_factory = sqlite3.Row
            papers = _rows(db, "papers")
            jobs = _rows(db, "paper_imports")
            for table, records in (("papers", papers), ("paper_imports", jobs)):
                for record in records:
                    paper_id = record["paper_id"]
                    pdf = f"pdfs/{paper_id}.pdf"
                    if not _PAPER_ID.fullmatch(paper_id) or pdf not in files:
                        raise ValueError(
                            f"Missing or invalid source PDF for {paper_id}"
                        )
                    if files[pdf] != paper_id.removeprefix("pdf-"):
                        raise ValueError(f"Source fingerprint mismatch for {paper_id}")
                    db.execute(
                        f"UPDATE {table} SET pdf_path = ? WHERE paper_id = ?",
                        (str(destination.resolve() / pdf), paper_id),
                    )
                    if table == "papers":
                        index = destination.resolve() / "indexes" / paper_id
                        db.execute(
                            "UPDATE papers SET index_dir = ? WHERE paper_id = ?",
                            (str(index), paper_id),
                        )
    return {
        "papers": len(papers),
        "indexes": sum(
            (destination / "indexes" / paper["paper_id"] / "manifest.json").is_file()
            for paper in papers
        ),
        "jobs": len(jobs),
    }
