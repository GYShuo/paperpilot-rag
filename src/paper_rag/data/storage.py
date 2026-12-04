from dataclasses import dataclass
from os import getenv
from pathlib import Path

DATABASE_NAME = "paper_library.sqlite3"


@dataclass(frozen=True)
class StoragePaths:
    database: Path
    indexes: Path
    uploads: Path


def storage_paths() -> StoragePaths:
    data_dir = getenv("PAPERPILOT_DATA_DIR")
    if data_dir:
        root = Path(data_dir).expanduser().resolve()
        return StoragePaths(root / DATABASE_NAME, root / "indexes", root / "pdfs")
    return StoragePaths(
        Path("storage/metadata") / DATABASE_NAME,
        Path("data/indexes/library"),
        Path("storage/metadata/uploaded_pdfs"),
    )
