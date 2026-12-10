import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest

from paper_rag.data.paper_library import PaperLibrary
from paper_rag.pipeline.paper_importer import import_paper_pdf
from paper_rag.retrieval.library_retriever import load_library_retriever
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.windowed_index_store import (
    IndexModelMismatchError,
    WindowedIndexStore,
)
from paper_rag.schemas import EmbeddingWindow, PaperDocument, SentenceTokenChunk


def make_chunk():
    text = "one two three four five six"

    return SentenceTokenChunk(
        chunk_id="paper-1:0:sentence-token:0",
        paper_id="paper-1",
        split="train",
        section_index=0,
        section_name="Introduction",
        text=text,
        token_count=6,
        sentence_count=3,
    )


def make_windows():
    chunk = make_chunk()

    return [
        EmbeddingWindow(
            window_id=f"{chunk.chunk_id}:embedding:0",
            parent_chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            split=chunk.split,
            section_index=chunk.section_index,
            section_name=chunk.section_name,
            window_index=0,
            text=chunk.text[0:18],
            start_char=0,
            end_char=18,
            token_start=0,
            token_end=4,
            token_count=6,
        ),
        EmbeddingWindow(
            window_id=f"{chunk.chunk_id}:embedding:1",
            parent_chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            split=chunk.split,
            section_index=chunk.section_index,
            section_name=chunk.section_name,
            window_index=1,
            text=chunk.text[8:],
            start_char=8,
            end_char=len(chunk.text),
            token_start=2,
            token_end=6,
            token_count=6,
        ),
    ]


def make_embeddings():
    return np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )


def make_store(tmp_path):
    return WindowedIndexStore(tmp_path / "windowed")


def save_index(store):
    store.save(
        chunks=[make_chunk()],
        windows=make_windows(),
        embeddings=make_embeddings(),
        model_name="fake-model",
        max_sequence_length=8,
        overlap_tokens=2,
        show_progress_bar=False,
    )


def test_save_and_load(tmp_path):
    store = make_store(tmp_path)

    chunks = [make_chunk()]
    windows = make_windows()
    embeddings = make_embeddings()

    store.save(
        chunks=chunks,
        windows=windows,
        embeddings=embeddings,
        model_name="fake-model",
        max_sequence_length=8,
        overlap_tokens=2,
        show_progress_bar=False,
    )

    loaded_chunks, loaded_windows, loaded_embeddings, manifest = store.load(
        expected_model_name="fake-model",
        show_progress_bar=False,
    )

    assert loaded_chunks == chunks
    assert loaded_windows == windows

    np.testing.assert_array_equal(
        loaded_embeddings,
        embeddings,
    )

    assert manifest["index_type"] == "windowed"
    assert manifest["num_chunks"] == 1
    assert manifest["num_windows"] == 2
    assert manifest["embedding_dimension"] == 2
    assert manifest["model_name"] == "fake-model"
    assert manifest["max_sequence_length"] == 8
    assert manifest["overlap_tokens"] == 2


def test_index_files_exist(tmp_path):
    store = make_store(tmp_path)

    save_index(store)

    assert store.exists()
    assert store.chunks_path.is_file()
    assert store.windows_path.is_file()
    assert store.embeddings_path.is_file()
    assert store.manifest_path.is_file()


def test_load_missing_index(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(FileNotFoundError):
        store.load(show_progress_bar=False)


def test_save_empty_chunks(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="empty chunk"):
        store.save(
            chunks=[],
            windows=make_windows(),
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_save_empty_windows(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="empty window"):
        store.save(
            chunks=[make_chunk()],
            windows=[],
            embeddings=np.empty((0, 2), dtype=np.float32),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_save_mismatched_embedding_count(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="do not match"):
        store.save(
            chunks=[make_chunk()],
            windows=make_windows(),
            embeddings=make_embeddings()[:1],
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_save_invalid_embedding_dimension(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="2D"):
        store.save(
            chunks=[make_chunk()],
            windows=make_windows(),
            embeddings=np.array([1.0, 0.0]),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_save_non_finite_embeddings(tmp_path):
    store = make_store(tmp_path)

    embeddings = make_embeddings()
    embeddings[0, 0] = np.nan

    with pytest.raises(ValueError, match="invalid values"):
        store.save(
            chunks=[make_chunk()],
            windows=make_windows(),
            embeddings=embeddings,
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_duplicate_chunk_ids(tmp_path):
    store = make_store(tmp_path)

    chunk = make_chunk()

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        store.save(
            chunks=[chunk, chunk.model_copy()],
            windows=make_windows(),
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_duplicate_window_ids(tmp_path):
    store = make_store(tmp_path)

    windows = make_windows()
    windows[1] = windows[1].model_copy(update={"window_id": windows[0].window_id})

    with pytest.raises(ValueError, match="Duplicate window ID"):
        store.save(
            chunks=[make_chunk()],
            windows=windows,
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_unknown_parent_chunk(tmp_path):
    store = make_store(tmp_path)

    windows = make_windows()
    windows[0] = windows[0].model_copy(update={"parent_chunk_id": "unknown-parent"})

    with pytest.raises(ValueError, match="unknown parent"):
        store.save(
            chunks=[make_chunk()],
            windows=windows,
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_window_metadata_mismatch(tmp_path):
    store = make_store(tmp_path)

    windows = make_windows()
    windows[0] = windows[0].model_copy(update={"paper_id": "another-paper"})

    with pytest.raises(ValueError, match="Metadata mismatch"):
        store.save(
            chunks=[make_chunk()],
            windows=windows,
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_window_text_mismatch(tmp_path):
    store = make_store(tmp_path)

    windows = make_windows()
    windows[0] = windows[0].model_copy(update={"text": "incorrect text"})

    with pytest.raises(ValueError, match="does not match parent"):
        store.save(
            chunks=[make_chunk()],
            windows=windows,
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_token_coverage_gap(tmp_path):
    store = make_store(tmp_path)

    windows = make_windows()
    windows[1] = windows[1].model_copy(update={"token_start": 5})

    with pytest.raises(ValueError, match="coverage gap"):
        store.save(
            chunks=[make_chunk()],
            windows=windows,
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_non_sequential_window_indices(tmp_path):
    store = make_store(tmp_path)

    windows = make_windows()
    windows[1] = windows[1].model_copy(update={"window_index": 3})

    with pytest.raises(ValueError, match="not sequential"):
        store.save(
            chunks=[make_chunk()],
            windows=windows,
            embeddings=make_embeddings(),
            model_name="fake-model",
            show_progress_bar=False,
        )


def test_window_exceeds_max_sequence_length(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="exceeds maximum"):
        store.save(
            chunks=[make_chunk()],
            windows=make_windows(),
            embeddings=make_embeddings(),
            model_name="fake-model",
            max_sequence_length=5,
            show_progress_bar=False,
        )


def test_invalid_model_name(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="Model name"):
        store.save(
            chunks=[make_chunk()],
            windows=make_windows(),
            embeddings=make_embeddings(),
            model_name=" ",
            show_progress_bar=False,
        )


def test_invalid_window_configuration(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ValueError, match="max_sequence_length"):
        store.save(
            chunks=[make_chunk()],
            windows=make_windows(),
            embeddings=make_embeddings(),
            model_name="fake-model",
            max_sequence_length=0,
            show_progress_bar=False,
        )


def test_load_wrong_model(tmp_path):
    store = make_store(tmp_path)

    save_index(store)

    with pytest.raises(ValueError, match="does not match"):
        store.load(
            expected_model_name="another-model",
            show_progress_bar=False,
        )


def test_load_manifest_count_mismatch(tmp_path):
    store = make_store(tmp_path)

    save_index(store)

    with store.manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    manifest["num_windows"] = 100

    with store.manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file)

    with pytest.raises(ValueError, match="Window count"):
        store.load(show_progress_bar=False)


def test_load_detects_wrong_index_type(tmp_path):
    store = make_store(tmp_path)

    save_index(store)

    with store.manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    manifest["index_type"] = "ordinary"

    with store.manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file)

    with pytest.raises(ValueError, match="Index type"):
        store.load(show_progress_bar=False)


def test_read_manifest_and_check_compatibility(tmp_path):
    store = make_store(tmp_path)
    assert store.read_manifest() is None
    missing = store.check_compatibility("sentence-transformers/all-MiniLM-L6-v2")
    assert missing.compatible is False
    assert missing.needs_reindex is False
    assert missing.reason == "missing"

    store.save(
        chunks=[make_chunk()],
        windows=make_windows(),
        embeddings=make_embeddings(),
        model_name="all-MiniLM-L6-v2",
        max_sequence_length=256,
        overlap_tokens=0,
        show_progress_bar=False,
    )

    assert store.read_manifest() is not None
    alias_ok = store.check_compatibility("sentence-transformers/all-MiniLM-L6-v2")
    assert alias_ok.compatible is True
    assert alias_ok.needs_reindex is False
    assert alias_ok.reason is None

    # Loading with canonical alias succeeds
    store.load(
        expected_model_name="sentence-transformers/all-MiniLM-L6-v2",
        show_progress_bar=False,
    )

    # Model mismatch
    mismatch = store.check_compatibility("BAAI/bge-base-en-v1.5")
    assert mismatch.compatible is False
    assert mismatch.needs_reindex is True
    assert mismatch.index_model == "all-MiniLM-L6-v2"
    assert mismatch.expected_model == "BAAI/bge-base-en-v1.5"
    assert mismatch.reason == "model_mismatch"

    with pytest.raises(IndexModelMismatchError) as exc_info:
        store.load(expected_model_name="BAAI/bge-base-en-v1.5", show_progress_bar=False)
    assert exc_info.value.index_model == "all-MiniLM-L6-v2"
    assert exc_info.value.expected_model == "BAAI/bge-base-en-v1.5"
    assert exc_info.value.index_dimension == 2

    # Max sequence length mismatch
    seq_mismatch = store.check_compatibility(
        "sentence-transformers/all-MiniLM-L6-v2",
        expected_max_seq_length=512,
    )
    assert seq_mismatch.compatible is False
    assert seq_mismatch.needs_reindex is True
    assert seq_mismatch.reason == "max_seq_length_mismatch"

    # Incompatible schema
    manifest = store.read_manifest()
    assert manifest is not None
    manifest["schema_version"] = 99
    store.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bad_schema = store.check_compatibility("all-MiniLM-L6-v2")
    assert bad_schema.compatible is False
    assert bad_schema.needs_reindex is True
    assert bad_schema.reason == "incompatible_schema"

    # Invalid JSON manifest
    store.manifest_path.write_text("{broken json", encoding="utf-8")
    assert store.read_manifest() is None
    bad_manifest = store.check_compatibility("all-MiniLM-L6-v2")
    assert bad_manifest.compatible is False
    assert bad_manifest.needs_reindex is True
    assert bad_manifest.reason == "invalid_manifest"


def test_paper_retriever_and_library_retriever_raise_index_model_mismatch(tmp_path):
    store = make_store(tmp_path)
    save_index(store)

    wrong_dim_embedder = SimpleNamespace(
        model_name="fake-model",
        dimension=768,
        max_seq_length=8,
        encode_query=lambda _q: np.zeros((768,), dtype=np.float32),
    )
    with pytest.raises(IndexModelMismatchError) as dim_exc:
        PaperRetriever.from_store(store, wrong_dim_embedder, show_progress_bar=False)
    assert dim_exc.value.index_dimension == 2
    assert dim_exc.value.expected_dimension == 768

    wrong_seq_embedder = SimpleNamespace(
        model_name="fake-model",
        dimension=2,
        max_seq_length=512,
        encode_query=lambda _q: np.zeros((2,), dtype=np.float32),
    )
    with pytest.raises(IndexModelMismatchError):
        PaperRetriever.from_store(store, wrong_seq_embedder, show_progress_bar=False)

    library = PaperLibrary(tmp_path / "library.db")
    pdf_path = tmp_path / "paper.pdf"
    pdf_bytes = b"%PDF-1.4\nfake"
    pdf_path.write_bytes(pdf_bytes)
    lib_paper_id = f"pdf-{sha256(pdf_bytes).hexdigest()}"
    lib_chunk = SentenceTokenChunk(
        chunk_id=f"{lib_paper_id}:0:sentence-token:0",
        paper_id=lib_paper_id,
        split="library",
        section_index=0,
        section_name="Introduction",
        text="one two three four five six",
        token_count=6,
        sentence_count=1,
    )
    lib_window = EmbeddingWindow(
        window_id=f"{lib_chunk.chunk_id}:embedding:0",
        parent_chunk_id=lib_chunk.chunk_id,
        paper_id=lib_paper_id,
        split="library",
        section_index=0,
        section_name="Introduction",
        window_index=0,
        text=lib_chunk.text,
        start_char=0,
        end_char=len(lib_chunk.text),
        token_start=0,
        token_end=6,
        token_count=6,
    )
    lib_store = WindowedIndexStore(tmp_path / "lib_index")
    lib_store.save(
        chunks=[lib_chunk],
        windows=[lib_window],
        embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="fake-model",
        max_sequence_length=8,
        overlap_tokens=0,
        show_progress_bar=False,
    )
    paper = PaperDocument(
        paper_id=lib_paper_id,
        title="Paper 1",
        abstract="",
        split="library",
    )
    library.register_indexed_paper(paper, pdf_path, lib_store.index_dir)

    with pytest.raises(IndexModelMismatchError):
        load_library_retriever(library, wrong_seq_embedder, [lib_paper_id])


def test_import_paper_pdf_skips_reusing_mismatched_index(tmp_path, monkeypatch):
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as document:
        document.set_metadata({"title": "Sample Study"})
        document.new_page().insert_text((72, 72), "The study observed 42 trials.")
        pdf_path.write_bytes(document.tobytes())

    class _FakeTokenizer:
        is_fast = True

        def num_special_tokens_to_add(self, pair=False):
            return 2

        def __call__(self, text, *, add_special_tokens, **kwargs):
            import re

            offsets = [m.span() for m in re.finditer(r"\S+", text)]
            ids = list(range(1, len(offsets) + 1))
            return {
                "input_ids": [101, *ids, 102] if add_special_tokens else ids,
                "offset_mapping": offsets,
            }

    active_model = "model-a"

    def make_fake_embedder(device=None):
        embedder = SimpleNamespace(
            model=SimpleNamespace(tokenizer=_FakeTokenizer()),
            model_name=active_model,
            max_seq_length=256,
            dimension=2,
        )
        embedder.count = lambda text: len(text.split()) + 2
        embedder.encode_windows = lambda windows, **kwargs: np.tile(
            np.array([[1.0, 0.0]], dtype=np.float32),
            (len(windows), 1),
        )
        embedder.encode_query = lambda _q: np.array([1.0, 0.0], dtype=np.float32)
        return embedder

    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", make_fake_embedder)
    monkeypatch.setenv("EMBEDDING_MODEL", "model-a")

    library = PaperLibrary(tmp_path / "library.db")
    index_root = tmp_path / "indexes"

    first_record, first_reused = import_paper_pdf(pdf_path, library, index_root)
    assert first_reused is False

    # Same model reuses existing index
    second_record, second_reused = import_paper_pdf(
        pdf_path, library, index_root, expected_model_name="model-a"
    )
    assert second_reused is True
    assert second_record.index_dir == first_record.index_dir

    # Switched model must NOT reuse mismatched index; builds fresh one instead
    active_model = "model-b"
    monkeypatch.setenv("EMBEDDING_MODEL", "model-b")
    third_record, third_reused = import_paper_pdf(pdf_path, library, index_root)
    assert third_reused is False
    assert third_record.index_dir != first_record.index_dir
    assert WindowedIndexStore(third_record.index_dir).read_manifest()["model_name"] == "model-b"


def test_retrievers_handle_null_or_missing_max_sequence_length(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    pdf_bytes = b"%PDF-1.4\nlegacy-seq"
    pdf_path.write_bytes(pdf_bytes)
    paper_id = f"pdf-{sha256(pdf_bytes).hexdigest()}"
    chunk = SentenceTokenChunk(
        chunk_id=f"{paper_id}:0:sentence-token:0",
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Introduction",
        text="one two three four five six",
        token_count=6,
        sentence_count=1,
    )
    window = EmbeddingWindow(
        window_id=f"{chunk.chunk_id}:embedding:0",
        parent_chunk_id=chunk.chunk_id,
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Introduction",
        window_index=0,
        text=chunk.text,
        start_char=0,
        end_char=len(chunk.text),
        token_start=0,
        token_end=6,
        token_count=6,
    )
    store = WindowedIndexStore(tmp_path / "legacy_seq_index")
    store.save(
        chunks=[chunk],
        windows=[window],
        embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="fake-model",
        max_sequence_length=None,
        overlap_tokens=0,
        show_progress_bar=False,
    )
    library = PaperLibrary(tmp_path / "library.db")
    library.register_indexed_paper(
        PaperDocument(paper_id=paper_id, title="Legacy Paper", abstract="", split="library"),
        pdf_path,
        store.index_dir,
    )
    embedder = SimpleNamespace(
        model_name="fake-model",
        dimension=2,
        max_seq_length=256,
        encode_query=lambda _q: np.array([1.0, 0.0], dtype=np.float32),
    )

    # Case 1: max_sequence_length is None (saved by default when omitted)
    assert store.check_compatibility("fake-model").compatible is True
    retriever = PaperRetriever.from_store(store, embedder, show_progress_bar=False)
    assert paper_id in retriever.paper_ids
    lib_retriever, _ = load_library_retriever(library, embedder, [paper_id])
    assert lib_retriever is not None

    # Case 2: max_sequence_length key omitted from legacy manifest.json
    manifest = store.read_manifest()
    assert manifest is not None
    manifest.pop("max_sequence_length", None)
    store.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert store.check_compatibility("fake-model").compatible is True
    retriever2 = PaperRetriever.from_store(store, embedder, show_progress_bar=False)
    assert paper_id in retriever2.paper_ids
    lib_retriever2, _ = load_library_retriever(library, embedder, [paper_id])
    assert lib_retriever2 is not None
