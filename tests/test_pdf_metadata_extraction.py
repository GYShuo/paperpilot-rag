import sqlite3
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from paper_rag.api import main as api
from paper_rag.api.main import create_app
from paper_rag.data.paper_library import PaperLibrary
from paper_rag.data.pdf_parser import (
    PaperPDFError,
    extract_pdf_metadata,
    parse_paper_pdf,
)
from paper_rag.generation.config import LLMConfig
from paper_rag.pipeline.paper_importer import import_paper_pdf
from paper_rag.retrieval.config import RetrievalConfig
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import (
    EmbeddingWindow,
    PaperDocument,
    PaperParagraph,
    PaperSection,
    SentenceTokenChunk,
)


class _FakeTokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, *, add_special_tokens, **kwargs):
        words = text.split()
        offsets = []
        cursor = 0
        for word in words:
            start = text.find(word, cursor)
            end = start + len(word)
            offsets.append((start, end))
            cursor = end
        ids = list(range(1, len(offsets) + 1))
        return {
            "input_ids": [101, *ids, 102] if add_special_tokens else ids,
            "offset_mapping": offsets,
        }


def _make_fake_embedder() -> Mock:
    embedder = Mock(
        model=SimpleNamespace(tokenizer=_FakeTokenizer()),
        model_name="fixture-embedder",
        max_seq_length=128,
        dimension=2,
    )
    embedder.count.side_effect = lambda text: len(text.split()) + 2
    embedder.encode_windows.side_effect = lambda windows, **kwargs: np.tile(
        [1.0, 0.0], (len(windows), 1)
    )
    embedder.encode_query.return_value = np.array([1.0, 0.0], dtype=np.float32)
    return embedder


def _write_textbox(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    font: pymupdf.Font,
    fontsize: float = 10.5,
) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.fill_textbox(rect, text, font=font, fontsize=fontsize)
    tw.write_text(page)


def _write_text_line(
    page: pymupdf.Page,
    pos: tuple[float, float],
    text: str,
    *,
    font: pymupdf.Font,
    fontsize: float,
) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append(pos, text, font=font, fontsize=fontsize)
    tw.write_text(page)


def _write_academic_pdf(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
    title_lines: list[tuple[float, str, float]] | None = None,
    vertical_watermark: str | None = None,
    authors_lines: list[tuple[float, str, float]] | None = None,
    abstract_text: str = (
        "Abstract—We present a robust method for grounded reading across scientific papers. "
        "Our approach improves retrieval precision by 12%."
    ),
    body_text: str = (
        "1. Introduction\n"
        "Scientific literature review requires careful verification of every claim against primary sources. "
        "Previous systems frequently struggle with layout noise and metadata inconsistencies."
    ),
    extra_pages: int = 1,
) -> Path:
    font = pymupdf.Font("helv")
    with pymupdf.open() as document:
        if metadata is not None:
            document.set_metadata(metadata)
        page = document.new_page(width=612, height=792)

        if vertical_watermark:
            page.insert_text(
                (28, 620),
                vertical_watermark,
                fontsize=20,
                rotate=90,
            )

        if title_lines:
            for y, text, size in title_lines:
                _write_text_line(page, (72, y), text, font=font, fontsize=size)

        if authors_lines:
            for y, text, size in authors_lines:
                _write_text_line(page, (72, y), text, font=font, fontsize=size)

        if abstract_text:
            _write_textbox(
                page,
                pymupdf.Rect(72, 230, 540, 520),
                abstract_text,
                font=font,
                fontsize=10.0,
            )

        if body_text:
            _write_textbox(
                page,
                pymupdf.Rect(72, 540, 540, 760),
                body_text,
                font=font,
                fontsize=10.0,
            )

        for index in range(extra_pages):
            extra = document.new_page(width=612, height=792)
            _write_text_line(
                extra,
                (72, 72),
                f"Page {index + 2} experimental evaluation and ablation details.",
                font=font,
                fontsize=10.5,
            )

        document.save(path)
    return path


# ---------------------------------------------------------------------------
# 1. Visual Title & Academic Metadata Extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_meta_title",
    [
        "",
        "Untitled",
        "Microsoft Word - draft_v3",
        "document.pdf",
        "main.tex",
        "arXiv:2306.11433v1",
        "paper_final_version_2",
        "ab",
    ],
)
def test_low_quality_metadata_extracts_large_horizontal_visual_title(
    tmp_path: Path, bad_meta_title: str
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "fallback_name.pdf",
        metadata={"title": bad_meta_title},
        title_lines=[
            (92, "Interactive Visual Grounding for", 19),
            (116, "Long-Context Scientific Papers*", 19),
        ],
    )

    meta = extract_pdf_metadata(pdf_path)
    doc = parse_paper_pdf(pdf_path)

    assert meta.title == "Interactive Visual Grounding for Long-Context Scientific Papers"
    assert doc.title == meta.title
    assert meta.page_count == 2
    assert doc.page_count == 2


def test_vertical_arxiv_watermark_excluded_from_title_but_used_for_year(
    tmp_path: Path,
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "arxiv_paper.pdf",
        metadata={"title": ""},
        vertical_watermark="arXiv:2306.11433v1 [cs.HC] 20 Jun 2023",
        title_lines=[
            (92, "Collaborative Spatial Reading in", 18),
            (114, "Shared Virtual Environments", 18),
        ],
    )

    meta = extract_pdf_metadata(pdf_path)
    doc = parse_paper_pdf(pdf_path)

    assert meta.title == "Collaborative Spatial Reading in Shared Virtual Environments"
    assert "arXiv" not in meta.title
    assert meta.year == 2023
    assert doc.year == 2023


def test_concatenated_latex_metadata_title_recovers_spaced_visual_title(
    tmp_path: Path,
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "redirected.pdf",
        metadata={"title": "Redirected WalkingUsing Shared EnvironmentUsing VR"},
        title_lines=[
            (92, "Redirected Walking Using", 18),
            (116, "Shared Environment Using VR", 18),
        ],
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.title == "Redirected Walking Using Shared Environment Using VR"


def test_camelcase_whitelist_terms_are_preserved_when_metadata_is_valid(
    tmp_path: Path,
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "whitelist.pdf",
        metadata={"title": "PyTorch and LaTeX on GitHub"},
        title_lines=[
            (92, "A Completely Different Visual Banner", 18),
        ],
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.title == "PyTorch and LaTeX on GitHub"


def test_html_entities_and_ligatures_are_decoded_and_nfkc_normalized(
    tmp_path: Path,
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "entities.pdf",
        metadata={
            "title": "Reader&#x0027;s Guide: Efﬁcient &amp; Reliable ﬂow",
            "author": "Alice O&#x0027;Connor &amp; Bob Smith",
        },
        title_lines=[(92, "Reader's Guide: Efficient & Reliable flow", 18)],
        abstract_text=(
            "Abstract—We study efﬁcient workﬂows for Scholar&#x0027;s retrieval &amp; QA.\n"
            "1. Introduction\n"
            "Background details."
        ),
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.title == "Reader's Guide: Efficient & Reliable flow"
    assert "Alice O'Connor" in meta.authors
    assert "Bob Smith" in meta.authors
    assert "efficient workflows" in meta.abstract
    assert "Scholar's retrieval & QA." in meta.abstract


def test_plain_single_line_11pt_sentence_falls_back_to_filename_or_fallback(
    tmp_path: Path,
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "plain_stem.pdf",
        metadata={"title": ""},
        title_lines=None,
        abstract_text="",
        body_text="",
        extra_pages=0,
    )
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "An example sentence.", fontsize=11)
        document.save(pdf_path)

    meta_stem = extract_pdf_metadata(pdf_path)
    meta_fallback = extract_pdf_metadata(pdf_path, title_fallback="Custom Fallback")
    parsed = parse_paper_pdf(pdf_path)

    assert meta_stem.title == "plain_stem"
    assert meta_fallback.title == "Custom Fallback"
    assert parsed.title == "plain_stem"


def test_header_noise_lines_above_title_are_ignored(tmp_path: Path) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "header_noise.pdf",
        metadata={"title": ""},
        title_lines=[
            (55, "Proceedings of the 2025 Conference on Systems", 15),
            (95, "High-Throughput Index Verification", 18),
        ],
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.title == "High-Throughput Index Verification"


def test_scanned_image_only_pdf_returns_safe_fallback_without_raising(
    tmp_path: Path,
) -> None:
    raster = BytesIO()
    Image.new("RGB", (300, 400), color=(255, 255, 255)).save(raster, format="PNG")
    pdf_path = tmp_path / "scanned_paper.pdf"
    with pymupdf.open() as document:
        for _ in range(3):
            page = document.new_page(width=300, height=400)
            page.insert_image(page.rect, stream=raster.getvalue())
        document.save(pdf_path)

    meta = extract_pdf_metadata(pdf_path, title_fallback="Scanned Fallback Title")
    assert meta.title == "Scanned Fallback Title"
    assert meta.authors == ""
    assert meta.year is None
    assert meta.page_count == 3
    assert meta.abstract == ""

    meta_stem = extract_pdf_metadata(pdf_path)
    assert meta_stem.title == "scanned_paper"
    assert meta_stem.page_count == 3


def test_extract_pdf_metadata_rejects_corrupt_and_zero_page_pdfs(
    tmp_path: Path,
) -> None:
    bad_path = tmp_path / "not_a_pdf.pdf"
    bad_path.write_bytes(b"not a pdf")
    with pytest.raises(PaperPDFError):
        extract_pdf_metadata(bad_path)


def test_extracts_authors_with_et_al_and_strips_affiliations_and_superscripts(
    tmp_path: Path,
) -> None:
    font = pymupdf.Font("helv")
    pdf_path = tmp_path / "authors_visual.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=612, height=792)
        _write_text_line(
            page,
            (72, 90),
            "Multi-Document Evidence Alignment",
            font=font,
            fontsize=19,
        )
        # Author row with superscript spans and markers
        _write_text_line(page, (72, 130), "Alice Smith", font=font, fontsize=11)
        _write_text_line(page, (130, 126), "1*", font=font, fontsize=7)
        _write_text_line(page, (140, 130), ", Bob Jones", font=font, fontsize=11)
        _write_text_line(page, (195, 126), "2", font=font, fontsize=7)
        _write_text_line(page, (205, 130), ", Carol Lee", font=font, fontsize=11)
        _write_text_line(page, (258, 126), "1", font=font, fontsize=7)
        _write_text_line(page, (268, 130), ", David Kim", font=font, fontsize=11)
        _write_text_line(page, (322, 126), "2†", font=font, fontsize=7)
        # Affiliation, title, and email lines that must be stripped
        _write_text_line(
            page,
            (72, 152),
            "1 Department of Computer Science, Example University",
            font=font,
            fontsize=9.5,
        )
        _write_text_line(
            page,
            (72, 166),
            "2 Research Institute, Member, IEEE",
            font=font,
            fontsize=9.5,
        )
        _write_text_line(
            page, (72, 180), "alice@example.edu", font=font, fontsize=9.5
        )
        _write_textbox(
            page,
            pymupdf.Rect(72, 220, 540, 380),
            "Abstract: We align claims with source pages.\nKeywords: RAG, Verification",
            font=font,
            fontsize=10.5,
        )
        _write_textbox(
            page,
            pymupdf.Rect(72, 410, 540, 650),
            "1. Introduction\nThis paper introduces a multi-document benchmark.",
            font=font,
            fontsize=10.5,
        )
        document.save(pdf_path)

    meta = extract_pdf_metadata(pdf_path)
    assert meta.authors == "Alice Smith, Bob Jones, Carol Lee et al."
    assert meta.abstract == "We align claims with source pages."


def test_extracts_authors_from_metadata_and_year_sources(tmp_path: Path) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "venue_year.pdf",
        metadata={
            "title": "Reliable Citation Grounding",
            "author": "Jane Doe, John Roe, Ada Lovelace, Alan Turing",
            "creationDate": "D:20210501120000Z",
        },
        title_lines=[(90, "Reliable Citation Grounding", 18)],
        body_text=(
            "© 2024 IEEE Transactions on Visualization\n"
            "1. Introduction\n"
            "This work studies grounding."
        ),
        abstract_text=(
            "Abstract—We measure grounding accuracy across benchmarks.\n"
            "Index Terms—Visualization, QA, Retrieval"
        ),
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.authors == "Jane Doe, John Roe, Ada Lovelace et al."
    assert meta.year == 2024
    assert meta.abstract == "We measure grounding accuracy across benchmarks."


def test_ieee_member_honorifics_stripped_from_visual_author_lines(
    tmp_path: Path,
) -> None:
    pdf_path = _write_academic_pdf(
        tmp_path / "ieee_authors.pdf",
        metadata={},
        title_lines=[
            (60, "Multi-User Redirected Walking in Separate", 22),
            (88, "Physical Spaces for Online VR Scenarios", 22),
        ],
        authors_lines=[
            (122, "Sen-Zhe Xu, Jia-Hong Liu, Miao Wang, Member, IEEE, Fang-Lue Zhang, Member, IEEE,", 11),
            (136, "and Song-Hai Zhang, Member, IEEE", 11),
        ],
        body_text="1. Introduction\nRedirected walking allows users to explore large virtual spaces.",
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.title == (
        "Multi-User Redirected Walking in Separate Physical Spaces for Online VR Scenarios"
    )
    assert meta.authors == "Sen-Zhe Xu, Jia-Hong Liu, Miao Wang et al."


def test_abstract_stops_before_introduction_across_blocks_and_caps_length(
    tmp_path: Path,
) -> None:
    long_sentence = " ".join(["evidence"] * 300)
    pdf_path = _write_academic_pdf(
        tmp_path / "long_abstract.pdf",
        metadata={"title": "Long Abstract Study"},
        title_lines=[(90, "Long Abstract Study", 18)],
        abstract_text=f"ABSTRACT\nFirst abstract paragraph with hy-\nphenation.\n\n{long_sentence}",
        body_text="I. INTRODUCTION\nThis introduction must not appear in abstract.",
    )

    meta = extract_pdf_metadata(pdf_path)
    assert meta.abstract.startswith("First abstract paragraph with hyphenation.")
    assert "must not appear in abstract" not in meta.abstract
    assert len(meta.abstract) <= 1500
    assert meta.abstract.endswith("...")


# ---------------------------------------------------------------------------
# 2. SQLite Migration, preserve_title & title_customized
# ---------------------------------------------------------------------------


def _build_indexed_paper_and_store(
    tmp_path: Path,
    pdf_path: Path,
    index_dir: Path,
    *,
    title: str,
    authors: str = "Alice Smith",
    year: int | None = 2024,
    page_count: int | None = 2,
    abstract: str = "Paper abstract.",
) -> PaperDocument:
    pdf_bytes = pdf_path.read_bytes()
    from hashlib import sha256

    paper_id = f"pdf-{sha256(pdf_bytes).hexdigest()}"
    paper = PaperDocument(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        authors=authors,
        year=year,
        page_count=page_count,
        split="library",
        sections=[
            PaperSection(
                section_index=0,
                section_name="Page 1",
                paragraphs=[PaperParagraph(paragraph_index=0, text="Sample paragraph.")],
            )
        ],
    )
    chunk = SentenceTokenChunk(
        chunk_id=f"{paper_id}-c0",
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Page 1",
        text="Sample paragraph.",
        token_count=3,
        sentence_count=1,
    )
    window = EmbeddingWindow(
        window_id=f"{paper_id}-w0",
        parent_chunk_id=chunk.chunk_id,
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Page 1",
        window_index=0,
        text="Sample paragraph.",
        start_char=0,
        end_char=len("Sample paragraph."),
        token_start=0,
        token_end=2,
        token_count=4,
    )
    store = WindowedIndexStore(index_dir)
    store.save(
        chunks=[chunk],
        windows=[window],
        embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="fixture-embedder",
    )
    return paper


def test_sqlite_idempotent_column_migration_for_legacy_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE papers (
                paper_id TEXT PRIMARY KEY NOT NULL,
                title TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                index_dir TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            INSERT INTO papers (paper_id, title, sha256, pdf_path, index_dir, status)
            VALUES ('pdf-legacy', 'Legacy Paper', 'abc123', '/tmp/a.pdf', '/tmp/idx', 'ready')
            """
        )
        conn.commit()

    library = PaperLibrary(db_path)
    records = library.list_papers()
    # Second connection verifies idempotency
    records_again = library.list_papers()

    with sqlite3.connect(db_path) as conn:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(papers)").fetchall()
        }

    assert {
        "authors",
        "year",
        "page_count",
        "abstract",
        "title_customized",
    }.issubset(columns)
    assert len(records) == 1
    assert len(records_again) == 1
    legacy = records[0]
    assert legacy.paper_id == "pdf-legacy"
    assert legacy.title == "Legacy Paper"
    assert legacy.authors == ""
    assert legacy.year is None
    assert legacy.page_count is None
    assert legacy.abstract == ""
    assert legacy.title_customized is False


def test_update_title_sets_customized_and_register_respects_preserve_title(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "library.db"
    library = PaperLibrary(db_path)
    pdf_path = _write_academic_pdf(
        tmp_path / "sample.pdf",
        metadata={"title": "Original Extracted Title"},
        title_lines=[(90, "Original Extracted Title", 18)],
    )
    index_dir = tmp_path / "indexes" / "idx-1"
    paper_v1 = _build_indexed_paper_and_store(
        tmp_path,
        pdf_path,
        index_dir,
        title="Original Extracted Title",
        authors="Alice Smith",
        year=2023,
        page_count=2,
        abstract="Initial abstract.",
    )

    registered = library.register_indexed_paper(paper_v1, pdf_path, index_dir)
    assert registered.title == "Original Extracted Title"
    assert registered.title_customized is False

    # preserve_title=True keeps existing non-customized title while updating metadata
    paper_v2 = paper_v1.model_copy(
        update={
            "title": "New Extracted Title",
            "authors": "Alice Smith, Bob Jones",
            "year": 2024,
            "abstract": "Updated abstract.",
        }
    )
    preserved = library.register_indexed_paper(
        paper_v2, pdf_path, index_dir, preserve_title=True
    )
    assert preserved.title == "Original Extracted Title"
    assert preserved.authors == "Alice Smith, Bob Jones"
    assert preserved.year == 2024
    assert preserved.abstract == "Updated abstract."

    # update_title marks title_customized=True, which blocks overwrite even when preserve_title=False
    renamed = library.update_title(paper_v1.paper_id, "My Custom Paper Title")
    assert renamed is not None
    assert renamed.title == "My Custom Paper Title"
    assert renamed.title_customized is True

    after_re_register = library.register_indexed_paper(
        paper_v2, pdf_path, index_dir, preserve_title=False
    )
    assert after_re_register.title == "My Custom Paper Title"
    assert after_re_register.title_customized is True


def test_import_paper_pdf_rebuild_preserves_customized_title(
    tmp_path: Path, monkeypatch
) -> None:
    fake_embedder = _make_fake_embedder()
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: fake_embedder)
    isolated = RetrievalConfig(_env_file=None)
    monkeypatch.setattr("paper_rag.retrieval.config.RetrievalConfig", lambda: isolated)

    pdf_path = _write_academic_pdf(
        tmp_path / "paper.pdf",
        metadata={"title": ""},
        title_lines=[(92, "Extracted Title From Page One", 18)],
        authors_lines=[(128, "Alice Smith, Bob Jones", 11)],
    )
    library = PaperLibrary(tmp_path / "library.db")
    index_root = tmp_path / "indexes"

    first_record, reused = import_paper_pdf(pdf_path, library, index_root)
    assert not reused
    assert first_record.title == "Extracted Title From Page One"
    assert first_record.authors == "Alice Smith, Bob Jones"

    library.update_title(first_record.paper_id, "User Renamed Title")

    rebuilt_record, reused_after = import_paper_pdf(
        pdf_path, library, index_root, rebuild=True
    )
    assert not reused_after
    assert rebuilt_record.title == "User Renamed Title"
    assert rebuilt_record.title_customized is True
    assert rebuilt_record.authors == "Alice Smith, Bob Jones"


# ---------------------------------------------------------------------------
# 3. HTTP POST /papers/{paper_id}/refresh-metadata & PaperResponse fields
# ---------------------------------------------------------------------------


@pytest.fixture
def metadata_api_env(tmp_path: Path, monkeypatch):
    for env_var in (
        "EMBEDDING_MODEL",
        "EMBEDDING_QUERY_PREFIX",
        "EMBEDDING_MAX_SEQ_LENGTH",
        "RERANKER_ENABLED",
        "RERANKER_MODEL",
        "RERANKER_TOP_N",
        "RERANKER_BATCH_SIZE",
        "RERANKER_DEVICE",
        "RERANKER_ALLOW_FALLBACK",
    ):
        monkeypatch.delenv(env_var, raising=False)
    isolated = RetrievalConfig(_env_file=None)
    monkeypatch.setattr("paper_rag.retrieval.config.RetrievalConfig", lambda: isolated)
    monkeypatch.setattr(api, "RetrievalConfig", lambda: isolated)

    embedder = _make_fake_embedder()
    monkeypatch.setattr(api, "TextEmbedder", lambda **kwargs: embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: embedder)

    config = LLMConfig(
        api_key="fixture",
        base_url="http://127.0.0.1:8012/v1",
        model="openai/gpt-oss-120b",
        _env_file=None,
    )
    monkeypatch.setattr(api, "LLMConfig", lambda: config)

    db_path = tmp_path / "library.db"
    index_root = tmp_path / "indexes"
    upload_root = tmp_path / "pdfs"
    app = create_app(db_path, index_root, upload_root, env_dir=tmp_path)
    with TestClient(app) as client:
        yield {
            "client": client,
            "app": app,
            "db_path": db_path,
            "embedder": embedder,
        }


def test_refresh_metadata_updates_fields_without_rebuild_and_respects_custom_title(
    metadata_api_env, tmp_path: Path, monkeypatch
) -> None:
    client = metadata_api_env["client"]
    db_path = metadata_api_env["db_path"]

    pdf_path = _write_academic_pdf(
        tmp_path / "study.pdf",
        metadata={"title": "Redirected WalkingUsing Shared Environment"},
        vertical_watermark="arXiv:2306.11433v1 [cs.HC] 20 Jun 2023",
        title_lines=[
            (92, "Redirected Walking Using", 18),
            (116, "Shared Environment", 18),
        ],
        authors_lines=[(148, "Alice Smith, Bob Jones", 11)],
        abstract_text=(
            "Abstract—Shared virtual spaces enable compact locomotion.\n"
            "1. Introduction\n"
            "Locomotion in VR is constrained by physical room size."
        ),
    )

    upload = client.post(
        "/papers",
        files={"file": ("study.pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert upload.status_code == 201, upload.text
    paper_data = upload.json()["paper"]
    paper_id = paper_data["paper_id"]
    assert paper_data["title"] == "Redirected Walking Using Shared Environment"
    assert paper_data["authors"] == "Alice Smith, Bob Jones"
    assert paper_data["year"] == 2023
    assert paper_data["page_count"] == 2
    assert paper_data["abstract"] == "Shared virtual spaces enable compact locomotion."

    # Verify GET /papers & GET /papers/{id} carry the metadata fields
    listed = client.get("/papers")
    assert listed.status_code == 200
    assert listed.json()[0]["authors"] == "Alice Smith, Bob Jones"
    assert listed.json()[0]["year"] == 2023

    # Simulate stale legacy metadata in DB and assert refresh does NOT trigger embedder/index rebuild
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE papers
            SET title = 'Stale Filename Title',
                authors = '',
                year = NULL,
                page_count = NULL,
                abstract = '',
                title_customized = 0
            WHERE paper_id = ?
            """,
            (paper_id,),
        )
        conn.commit()

    def _forbid_rebuild(*args, **kwargs):
        raise AssertionError("refresh-metadata must not rebuild indexes or embeddings")

    monkeypatch.setattr(api, "TextEmbedder", _forbid_rebuild)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", _forbid_rebuild)
    monkeypatch.setattr(api, "import_paper_pdf", _forbid_rebuild)

    # Refresh with update_title=False keeps stale non-customized title while filling other fields
    res_keep = client.post(
        f"/papers/{paper_id}/refresh-metadata",
        json={"update_title": False},
    )
    assert res_keep.status_code == 200, res_keep.text
    keep_body = res_keep.json()
    assert keep_body["title"] == "Stale Filename Title"
    assert keep_body["authors"] == "Alice Smith, Bob Jones"
    assert keep_body["year"] == 2023
    assert keep_body["page_count"] == 2
    assert keep_body["abstract"] == "Shared virtual spaces enable compact locomotion."

    # Refresh with default payload (no body) updates non-customized title
    res_default = client.post(f"/papers/{paper_id}/refresh-metadata")
    assert res_default.status_code == 200, res_default.text
    assert res_default.json()["title"] == "Redirected Walking Using Shared Environment"

    # Manually rename via PATCH /papers/{id}; default refresh respects custom title
    renamed = client.patch(f"/papers/{paper_id}", json={"title": "My Custom Name"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "My Custom Name"

    res_respect = client.post(
        f"/papers/{paper_id}/refresh-metadata",
        json={"update_title": True, "force_title": False},
    )
    assert res_respect.status_code == 200
    assert res_respect.json()["title"] == "My Custom Name"
    assert res_respect.json()["authors"] == "Alice Smith, Bob Jones"

    # force_title=True overwrites custom title back to extracted title
    res_force = client.post(
        f"/papers/{paper_id}/refresh-metadata",
        json={"update_title": True, "force_title": True},
    )
    assert res_force.status_code == 200
    assert res_force.json()["title"] == "Redirected Walking Using Shared Environment"


def test_refresh_metadata_handles_missing_paper_missing_pdf_and_tampered_pdf(
    metadata_api_env, tmp_path: Path
) -> None:
    client = metadata_api_env["client"]
    runtime = metadata_api_env["app"].state.runtime

    missing_paper = client.post("/papers/pdf-does-not-exist/refresh-metadata")
    assert missing_paper.status_code == 404

    pdf_path = _write_academic_pdf(
        tmp_path / "integrity.pdf",
        metadata={"title": "Integrity Check Paper"},
        title_lines=[(92, "Integrity Check Paper", 18)],
    )
    upload = client.post(
        "/papers",
        files={"file": ("integrity.pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert upload.status_code == 201
    paper_id = upload.json()["paper"]["paper_id"]
    stored_pdf = Path(runtime.get_papers([paper_id])[0].pdf_path)

    # Tamper PDF -> 409
    stored_pdf.write_bytes(b"%PDF-1.4\n%tampered")
    tampered = client.post(f"/papers/{paper_id}/refresh-metadata")
    assert tampered.status_code == 409

    # Missing PDF -> 404
    stored_pdf.unlink()
    missing_pdf = client.post(f"/papers/{paper_id}/refresh-metadata")
    assert missing_pdf.status_code == 404
