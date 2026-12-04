from hashlib import sha256

import pytest

from paper_rag.data.import_jobs import ImportJobs
from paper_rag.data.library_snapshot import backup_library, restore_library
from paper_rag.data.storage import DATABASE_NAME


def test_backup_reschedules_in_flight_import_and_checks_file_integrity(tmp_path):
    database = tmp_path / DATABASE_NAME
    content = b"pending pdf contents"
    paper_id = f"pdf-{sha256(content).hexdigest()}"
    source = tmp_path / "pending.pdf"
    source.write_bytes(content)
    jobs = ImportJobs(database)
    jobs.enqueue(paper_id, source.name, source)
    jobs.claim("old-worker", lease_seconds=30)

    snapshot = tmp_path / "snapshot"
    assert backup_library(database, snapshot)["jobs"] == 1
    target = tmp_path / "recovered"
    assert restore_library(snapshot, target)["jobs"] == 1
    restored = ImportJobs(target / DATABASE_NAME)
    job = restored.get(paper_id)
    assert job.status == "queued"
    assert restored.claim("new-worker", lease_seconds=30).attempts == 2
    assert jobs.get(paper_id).status == "indexing"

    (snapshot / "pdfs" / f"{paper_id}.pdf").write_bytes(b"bad data")
    broken = tmp_path / "broken"
    with pytest.raises(ValueError, match="checksum mismatch"):
        restore_library(snapshot, broken)
    assert not broken.exists()


def test_restore_cannot_overwrite_an_existing_library(tmp_path):
    database = tmp_path / DATABASE_NAME
    ImportJobs(database).list()
    snapshot = tmp_path / "snapshot"
    backup_library(database, snapshot)
    with pytest.raises(FileExistsError):
        restore_library(snapshot, tmp_path)
