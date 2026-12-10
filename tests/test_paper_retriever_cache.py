import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paper_rag.data.import_jobs import ImportJobs
from paper_rag.data.paper_library import PaperLibrary
from paper_rag.data.paper_notes import PaperNotes
from paper_rag.data.research_topics import ResearchTopics
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import GenerationResult
from paper_rag.pipeline.paper_comparison import compare_papers
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.pipeline.study_scope import answer_study_scope
from paper_rag.retrieval.paper_retriever import PaperRetriever, PaperRetrieverCache
from paper_rag.retrieval.windowed_dense_retriever import WindowedDenseRetriever
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import EmbeddingWindow, PaperDocument, SentenceTokenChunk


def _make_retriever(paper_id: str, text: str = "Study method alpha") -> PaperRetriever:
    chunk = SentenceTokenChunk(
        chunk_id=f"{paper_id}-c1",
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Page 1",
        text=text,
        token_count=3,
        sentence_count=1,
    )
    window = EmbeddingWindow(
        window_id=f"{paper_id}-w1",
        parent_chunk_id=chunk.chunk_id,
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Page 1",
        window_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
        token_start=0,
        token_end=3,
        token_count=3,
    )
    embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
    return PaperRetriever(
        chunks=[chunk],
        windows=[window],
        embeddings=embeddings,
        encode_query=lambda _q: np.asarray([1.0, 0.0], dtype=np.float32),
    )


def _register_test_paper(
    library: PaperLibrary, tmp_path: Path, name: str, title: str
) -> tuple[str, Path, Path]:
    pdf_path = tmp_path / f"{name}.pdf"
    pdf_bytes = f"%PDF-1.4\n{name}".encode()
    pdf_path.write_bytes(pdf_bytes)
    paper_id = f"pdf-{sha256(pdf_bytes).hexdigest()}"
    index_dir = tmp_path / f"idx-{name}"

    chunk = SentenceTokenChunk(
        chunk_id=f"{paper_id}:0",
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Page 1",
        text="Measured result is 42.",
        token_count=4,
        sentence_count=1,
    )
    window = EmbeddingWindow(
        window_id=f"{paper_id}:0:w0",
        parent_chunk_id=chunk.chunk_id,
        paper_id=paper_id,
        split="library",
        section_index=0,
        section_name="Page 1",
        window_index=0,
        text=chunk.text,
        start_char=0,
        end_char=len(chunk.text),
        token_start=0,
        token_end=4,
        token_count=4,
    )
    store = WindowedIndexStore(index_dir)
    store.save(
        chunks=[chunk],
        windows=[window],
        embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
        model_name="fake-model",
        max_sequence_length=256,
        overlap_tokens=0,
        show_progress_bar=False,
    )
    paper = PaperDocument(
        paper_id=paper_id,
        title=title,
        abstract="",
        split="library",
    )
    library.register_indexed_paper(paper, pdf_path, index_dir)
    return paper_id, pdf_path, index_dir


def test_cache_rejects_non_positive_maxsize():
    with pytest.raises(ValueError, match="maxsize"):
        PaperRetrieverCache(maxsize=0)


def test_cache_hits_and_normalizes_index_dir_key(tmp_path):
    cache = PaperRetrieverCache(maxsize=4)
    index_dir = tmp_path / "paper-a"
    index_dir.mkdir()
    embedder = Mock()
    loads = 0

    def loader(store: WindowedIndexStore, _embedder) -> PaperRetriever:
        nonlocal loads
        loads += 1
        assert store.index_dir == index_dir.resolve()
        return _make_retriever("p1")

    first = cache.get_or_load("p1", index_dir, embedder, loader=loader)
    second = cache.get_or_load(
        "p1", index_dir / "." / ".." / "paper-a", embedder, loader=loader
    )

    assert first is second
    assert loads == 1


def test_cache_key_isolation_and_lru_eviction(tmp_path):
    cache = PaperRetrieverCache(maxsize=2)
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    embedder = Mock()
    load_calls: list[tuple[str, str]] = []

    def make_loader(pid: str):
        def _load(store: WindowedIndexStore, _embedder) -> PaperRetriever:
            load_calls.append((pid, store.index_dir.name))
            return _make_retriever(pid)

        return _load

    r1_a = cache.get_or_load("p1", dir_a, embedder, loader=make_loader("p1"))
    r1_b = cache.get_or_load("p1", dir_b, embedder, loader=make_loader("p1"))
    assert r1_a is not r1_b

    # Touch (p1, dir_a) so (p1, dir_b) becomes LRU
    assert cache.get_or_load("p1", dir_a, embedder, loader=make_loader("p1")) is r1_a
    # Insert (p2, dir_b), evicting (p1, dir_b)
    r2_b = cache.get_or_load("p2", dir_b, embedder, loader=make_loader("p2"))
    assert len(load_calls) == 3

    # (p1, dir_a) and (p2, dir_b) remain cached; (p1, dir_b) must reload
    assert cache.get_or_load("p1", dir_a, embedder, loader=make_loader("p1")) is r1_a
    assert cache.get_or_load("p2", dir_b, embedder, loader=make_loader("p2")) is r2_b
    assert len(load_calls) == 3

    reloaded = cache.get_or_load("p1", dir_b, embedder, loader=make_loader("p1"))
    assert reloaded is not r1_b
    assert len(load_calls) == 4


def test_cache_invalidate_by_paper_or_dir_and_clear(tmp_path):
    cache = PaperRetrieverCache(maxsize=4)
    dir_1 = tmp_path / "d1"
    dir_2 = tmp_path / "d2"
    dir_1.mkdir()
    dir_2.mkdir()
    embedder = Mock()

    cache.get_or_load("p1", dir_1, embedder, loader=lambda _s, _e: _make_retriever("p1"))
    cache.get_or_load("p1", dir_2, embedder, loader=lambda _s, _e: _make_retriever("p1"))
    r2 = cache.get_or_load(
        "p2", dir_1, embedder, loader=lambda _s, _e: _make_retriever("p2")
    )

    # Specific dir invalidation leaves other dir for same paper intact
    assert cache.invalidate("p1", dir_1) == 1
    assert cache.invalidate("p1", dir_1) == 0

    reloaded_p1_d2 = cache.get_or_load(
        "p1", dir_2, embedder, loader=lambda _s, _e: pytest.fail("should stay cached")
    )
    assert reloaded_p1_d2 is not None

    # Paper-wide invalidation removes all dirs for p1, leaves p2
    cache.get_or_load("p1", dir_1, embedder, loader=lambda _s, _e: _make_retriever("p1"))
    assert cache.invalidate("p1") == 2
    assert (
        cache.get_or_load(
            "p2", dir_1, embedder, loader=lambda _s, _e: pytest.fail("p2 stays cached")
        )
        is r2
    )

    cache.clear()
    reloaded_p2 = cache.get_or_load(
        "p2", dir_1, embedder, loader=lambda _s, _e: _make_retriever("p2")
    )
    assert reloaded_p2 is not r2


def test_cache_validates_paper_id_and_never_caches_exceptions(tmp_path):
    cache = PaperRetrieverCache()
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    embedder = Mock()

    with pytest.raises(ValueError, match="do not match"):
        cache.get_or_load(
            "expected-id",
            index_dir,
            embedder,
            loader=lambda _s, _e: _make_retriever("other-id"),
        )

    attempts = 0

    def flaky_loader(_s, _e):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("disk failure")
        return _make_retriever("expected-id")

    with pytest.raises(OSError, match="disk failure"):
        cache.get_or_load("expected-id", index_dir, embedder, loader=flaky_loader)

    retriever = cache.get_or_load(
        "expected-id", index_dir, embedder, loader=flaky_loader
    )
    assert attempts == 2
    assert "expected-id" in retriever.paper_ids


def test_cache_default_loader_calls_from_store(tmp_path, monkeypatch):
    cache = PaperRetrieverCache()
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    embedder = Mock()
    expected = _make_retriever("p1")
    from_store_mock = Mock(return_value=expected)
    monkeypatch.setattr(PaperRetriever, "from_store", from_store_mock)

    got = cache.get_or_load("p1", index_dir, embedder)

    assert got is expected
    from_store_mock.assert_called_once()
    call_args, call_kwargs = from_store_mock.call_args
    assert call_args[0].index_dir == index_dir.resolve()
    assert call_args[1] is embedder
    assert call_kwargs == {"show_progress_bar": False}


def test_cache_parallel_loads_and_invalidation_epoch_protection(tmp_path):
    cache = PaperRetrieverCache()
    dir_1 = tmp_path / "p1"
    dir_2 = tmp_path / "p2"
    dir_1.mkdir()
    dir_2.mkdir()
    embedder = Mock()

    started = Event()
    proceed = Event()
    stale = _make_retriever("p1")
    fresh = _make_retriever("p1")

    def slow_loader(_s, _e):
        started.set()
        assert proceed.wait(timeout=5)
        return stale

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_p1 = pool.submit(
            cache.get_or_load, "p1", dir_1, embedder, loader=slow_loader
        )
        assert started.wait(timeout=5)

        # Different paper loads immediately without blocking behind slow_loader
        p2_loaded = pool.submit(
            cache.get_or_load,
            "p2",
            dir_2,
            embedder,
            loader=lambda _s, _e: _make_retriever("p2"),
        ).result(timeout=2)
        assert "p2" in p2_loaded.paper_ids

        # Invalidate p1 while slow_loader is still in flight
        assert cache.invalidate("p1") == 0
        proceed.set()
        assert future_p1.result(timeout=5) is stale

    # Stale result must NOT have been inserted into cache
    got = cache.get_or_load("p1", dir_1, embedder, loader=lambda _s, _e: fresh)
    assert got is fresh

    # Also test clear() during in-flight load
    started.clear()
    proceed.clear()
    stale_2 = _make_retriever("p2")
    fresh_2 = _make_retriever("p2")

    def slow_p2(_s, _e):
        started.set()
        assert proceed.wait(timeout=5)
        return stale_2

    cache.invalidate("p2")
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(cache.get_or_load, "p2", dir_2, embedder, loader=slow_p2)
        assert started.wait(timeout=5)
        cache.clear()
        proceed.set()
        assert fut.result(timeout=5) is stale_2

    assert cache.get_or_load("p2", dir_2, embedder, loader=lambda _s, _e: fresh_2) is fresh_2


def test_paper_library_update_title_and_delete_with_lazy_tables(tmp_path):
    db_path = tmp_path / "library.db"
    library = PaperLibrary(db_path)

    # Fresh DB: unknown paper returns None / not_found
    assert library.update_title("missing", "New Title") is None
    assert library.delete_paper("missing").status == "not_found"

    paper_id, _, _ = _register_test_paper(library, tmp_path, "a", "Original Title")

    # Works for ready, archived, and unavailable (missing index dir on disk)
    updated = library.update_title(paper_id, "  Cleaned Title  ")
    assert updated is not None
    assert updated.title == "Cleaned Title"

    library.set_archived(paper_id, True)
    updated_archived = library.update_title(paper_id, "Archived Renamed")
    assert updated_archived is not None
    assert updated_archived.status == "archived"
    assert updated_archived.title == "Archived Renamed"

    with pytest.raises(ValueError, match="Title cannot be empty"):
        library.update_title(paper_id, "   ")

    # Delete succeeds even when optional tables (paper_imports, paper_notes, etc.) don't exist yet
    result = library.delete_paper(paper_id)
    assert result.status == "deleted"
    assert result.record is not None
    assert result.record.paper_id == paper_id
    assert result.job_pdf_path is None
    assert library.list_papers() == []


def test_paper_library_delete_across_all_tables_and_import_conflict_guard(tmp_path):
    db_path = tmp_path / "library.db"
    library = PaperLibrary(db_path)
    jobs = ImportJobs(db_path)
    notes = PaperNotes(db_path)
    topics = ResearchTopics(db_path)

    paper_id, pdf_path, _ = _register_test_paper(library, tmp_path, "b", "Paper B")
    library.set_reading_position(paper_id, 2)
    notes.save_note(paper_id, "My note", 0)
    bookmark = notes.save_bookmark(
        paper_id, "fp-1", "What is X?", '{"evidence_id": "E1"}'
    )
    topic = topics.create("Topic 1")
    topics.add_papers(topic.id, [paper_id])
    topics.capture_evidence(
        topic.id,
        paper_id,
        "fp-1",
        question=bookmark.question,
        citation_json=bookmark.citation_json,
    )

    queued_pdf = tmp_path / "queued.pdf"
    queued_pdf.write_bytes(pdf_path.read_bytes())
    jobs.enqueue(paper_id, "b.pdf", queued_pdf)

    # While queued -> conflict, nothing deleted
    blocked_queued = library.delete_paper(paper_id)
    assert blocked_queued.status == "importing"
    assert len(library.list_papers()) == 1

    # While indexing -> conflict, nothing deleted
    claimed = jobs.claim("worker-1", lease_seconds=30)
    assert claimed is not None and claimed.status == "indexing"
    blocked_indexing = library.delete_paper(paper_id)
    assert blocked_indexing.status == "importing"
    assert len(library.list_papers()) == 1

    # Once ready -> deletes from all 6 tables, preserves research_topic_evidence
    assert jobs.finish(paper_id, "worker-1", error=None)
    deleted = library.delete_paper(paper_id)
    assert deleted.status == "deleted"
    assert deleted.record is not None
    assert deleted.job_pdf_path == str(queued_pdf.resolve())
    assert library.list_papers() == []
    assert jobs.get(paper_id) is None
    assert topics.get(topic.id)[1] == []
    assert len(topics.list_evidence(topic.id)) == 1
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM paper_reading_positions WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM paper_notes WHERE paper_id = ?", (paper_id,)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM paper_bookmarks WHERE paper_id = ?", (paper_id,)
        ).fetchone()[0] == 0


def test_pipeline_on_stage_callbacks_and_study_scope_forwarding():
    retriever = _make_retriever("p1", "Participants reported 12 resets.")
    config = LLMConfig(
        _env_file=None,
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="test-model",
    )

    def make_gen(data):
        return GenerationResult(
            model="test-model",
            raw_text="{}",
            data=data,
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            latency_seconds=0.01,
            finish_reason="stop",
        )

    llm_client = Mock()
    llm_client.config = config
    llm_client.generate_json.side_effect = [
        make_gen({"query": "participant resets"}),
        make_gen({"answer": "12 resets", "answerable": True, "citations": ["E1"]}),
    ]

    pipeline = RAGPipeline(retriever, llm_client, lambda text: len(text.split()))
    stages: list[str] = []
    pipeline.answer("p1", "有多少次重置？", on_stage=stages.append)
    assert stages == ["翻译查询", "检索 1 篇论文", "生成回答", "核对原文引文与数值"]

    # English query skips 翻译查询
    llm_client.generate_json.side_effect = [
        make_gen({"answer": "12 resets", "answerable": True, "citations": ["E1"]}),
    ]
    en_stages: list[str] = []
    pipeline.answer("p1", "How many resets?", on_stage=en_stages.append)
    assert en_stages == ["检索 1 篇论文", "生成回答", "核对原文引文与数值"]

    # answer_study_scope forwards on_stage to both passes and aborts before pass 2 if cancelled
    class _Cancelled(Exception):
        pass

    pass_stages: list[str] = []

    def cancel_on_second_generation(stage: str) -> None:
        pass_stages.append(stage)
        if stage == "生成回答":
            raise _Cancelled()

    llm_client.generate_json.side_effect = [make_gen({"query": "measured outcomes"})]
    with pytest.raises(_Cancelled):
        answer_study_scope(
            pipeline,
            "p1",
            "What are the measured results and limitations?",
            on_stage=cancel_on_second_generation,
        )
    assert pass_stages == ["检索 1 篇论文", "生成回答"]


def test_compare_papers_emits_stages_in_order():
    r1 = _make_retriever("p1", "Paper 1 measured 10 ms.")
    r2 = _make_retriever("p2", "Paper 2 measured 20 ms.")
    chunks = list(r1._chunks_by_id.values()) + list(r2._chunks_by_id.values())
    windows = list(r1._windows) + list(r2._windows)
    embeddings = np.vstack([r1._embeddings, r2._embeddings])

    embedder = SimpleNamespace(
        encode_query=lambda _q: np.asarray([1.0, 0.0], dtype=np.float32)
    )
    dense_retriever = WindowedDenseRetriever(embedder)
    dense_retriever.chunks = chunks
    dense_retriever.windows = windows
    dense_retriever.embeddings = embeddings

    config = LLMConfig(
        _env_file=None,
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="test-model",
    )
    llm_client = Mock()
    llm_client.config = config
    llm_client.generate_json.side_effect = [
        GenerationResult(
            model="test-model",
            raw_text="{}",
            data={"query": "measured latency"},
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            latency_seconds=0.01,
            finish_reason="stop",
        ),
        GenerationResult(
            model="test-model",
            raw_text="{}",
            data={
                "claims": [
                    {
                        "text": "Paper 1 achieved 10 ms while Paper 2 achieved 20 ms.",
                        "citations": [
                            {"evidence_id": "E1", "quote": "10 ms"},
                            {"evidence_id": "E2", "quote": "20 ms"},
                        ],
                    }
                ]
            },
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            latency_seconds=0.01,
            finish_reason="stop",
        ),
    ]

    stages: list[str] = []
    budget = ContextBudget.for_comparison(config.max_completion_tokens)
    result = compare_papers(
        question="两篇论文的延迟分别是多少？",
        retriever=dense_retriever,
        paper_titles={"p1": "Paper 1", "p2": "Paper 2"},
        llm_client=llm_client,
        count_tokens=lambda text: len(text.split()),
        budget=budget,
        cited_claims=True,
        on_stage=stages.append,
    )

    assert result.answerable is True
    assert stages == ["翻译查询", "检索 2 篇论文", "生成回答", "核对原文引文与数值"]
