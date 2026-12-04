from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import HTTPException, UploadFile

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class StoredPDF:
    path: Path
    filename: str
    paper_id: str
    created: bool


def store_pdf(
    file: UploadFile, root: Path, lock: Lock, *, stable_name: bool = False
) -> StoredPDF:
    filename = (file.filename or "paper.pdf").replace("\\", "/").replace("\x00", "")
    stem = Path(filename).stem[:80] or "paper"
    filename = f"{stem}.pdf"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".upload-", dir=root) as directory:
        staged = Path(directory) / "incoming.pdf"
        digest = sha256()
        size = 0
        with staged.open("wb") as target:
            while content := file.file.read(1024 * 1024):
                size += len(content)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF 最大为 50 MiB。")
                digest.update(content)
                target.write(content)

        fingerprint = digest.hexdigest()
        with lock:
            folder = root / fingerprint
            folder.mkdir(exist_ok=True)
            if stable_name:
                path = folder / "source.pdf"
            else:
                path = next(folder.glob("*.pdf"), folder / filename)
            created = not path.exists()
            staged.replace(path)
        return StoredPDF(path, filename, f"pdf-{fingerprint}", created)
