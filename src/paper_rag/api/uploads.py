from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import pymupdf
from fastapi import HTTPException, UploadFile
from PIL import Image

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
_IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


@dataclass(frozen=True)
class StoredPDF:
    path: Path
    filename: str
    paper_id: str
    created: bool


def _image_as_pdf(staged: Path, image_format: str) -> bytes:
    try:
        with Image.open(staged, formats=[image_format]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413, detail="图片最多支持 2500 万像素。"
                )
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(
                    status_code=422, detail="请上传单张 PNG 或 JPEG 图片。"
                )
        with pymupdf.open(
            stream=staged.read_bytes(), filetype=image_format.lower()
        ) as document:
            return document.convert_to_pdf()
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413, detail="图片最多支持 2500 万像素。"
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="无法读取此 PNG 或 JPEG 图片。"
        ) from exc


def store_pdf(
    file: UploadFile, root: Path, lock: Lock, *, stable_name: bool = False
) -> StoredPDF:
    filename = (file.filename or "paper.pdf").replace("\\", "/").replace("\x00", "")
    stem = Path(filename).stem[:80] or "paper"
    suffix = Path(filename).suffix.lower()
    image_format = _IMAGE_FORMATS.get(suffix)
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
                    raise HTTPException(status_code=413, detail="文件最大为 50 MiB。")
                digest.update(content)
                target.write(content)

        if image_format:
            pdf = _image_as_pdf(staged, image_format)
            if len(pdf) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413, detail="转换后的 PDF 最大为 50 MiB。"
                )
            staged.write_bytes(pdf)
            digest = sha256(pdf)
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
        return StoredPDF(
            path,
            f"{stem}{suffix}" if image_format else filename,
            f"pdf-{fingerprint}",
            created,
        )
