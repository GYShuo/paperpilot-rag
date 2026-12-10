from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from paper_rag.data.paper_library import PaperLibrary, PaperRecord
from paper_rag.data.pdf_parser import PaperPDFError, parse_paper_pdf
from paper_rag.retrieval.config import resolve_embed_model_name
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore


def import_paper_pdf(
    pdf_path: Path,
    library: PaperLibrary,
    index_root: Path,
    device: str | None = None,
    batch_size: int = 4,
    *,
    title_fallback: str | None = None,
    max_pages: int | None = None,
    expected_paper_id: str | None = None,
    rebuild: bool = False,
    expected_model_name: str | None = None,
) -> tuple[PaperRecord, bool]:
    """Import a PDF and report whether a completed index was reused."""
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    pdf_path = pdf_path.resolve()
    paper = parse_paper_pdf(
        pdf_path, title_fallback=title_fallback, max_pages=max_pages
    )
    if expected_paper_id is not None and paper.paper_id != expected_paper_id:
        raise PaperPDFError("上传文件内容已变化，请重新上传。")
    index_dir = index_root.resolve() / paper.paper_id
    registered = next(
        (
            record
            for record in library.list_papers()
            if record.paper_id == paper.paper_id
        ),
        None,
    )

    if not rebuild:
        active_model = resolve_embed_model_name(expected_model_name)
        previous_dir = (
            Path(registered.index_dir) if registered is not None else index_dir
        )
        for candidate in dict.fromkeys((previous_dir, index_dir)):
            if candidate.is_dir():
                compat = WindowedIndexStore(candidate).check_compatibility(active_model)
                if not compat.compatible:
                    continue
                try:
                    return library.register_indexed_paper(
                        paper, pdf_path, candidate
                    ), True
                except (OSError, EOFError, TypeError, ValueError):
                    # Leave existing files in place for requests already using them.
                    continue

    if rebuild or index_dir.exists():
        index_dir = index_dir.with_name(f"{paper.paper_id}-{uuid4().hex}")

    # Load the encoder only when a new index is needed.
    from paper_rag.pipeline.windowed_index_builder import build_windowed_index
    from paper_rag.retrieval.embedder import TextEmbedder

    index_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".import-", dir=index_dir.parent) as directory:
        staged_index = Path(directory) / "index"
        embedder = TextEmbedder(device=device)
        build_windowed_index(
            papers=[paper],
            embedder=embedder,
            store=WindowedIndexStore(staged_index),
            chunk_token_counter=embedder,
            batch_size=batch_size,
            source_label=str(pdf_path),
        )

        try:
            staged_index.rename(index_dir)
        except OSError:
            # A concurrent import may have published this index first.
            if not index_dir.is_dir():
                raise
            return library.register_indexed_paper(
                paper, pdf_path, index_dir, preserve_title=rebuild
            ), True

    return library.register_indexed_paper(
        paper, pdf_path, index_dir, preserve_title=rebuild
    ), False
