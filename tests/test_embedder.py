import sys
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paper_rag.retrieval.config import (
    DEFAULT_MODEL_NAME,
    RetrievalConfig,
    canonical_embed_model_name,
    resolve_embed_model_name,
)
from paper_rag.retrieval.embedder import (
    DEFAULT_QUERY_PREFIXES,
    TextEmbedder,
    resolve_embed_device,
)
from paper_rag.schemas import EmbeddingWindow


class FakeTokenizer:
    """A deterministic tokenizer for unit tests."""

    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=True,
    ):
        tokens = text.split()

        if add_special_tokens:
            tokens = ["[CLS]", *tokens, "[SEP]"]

        return {"input_ids": tokens}


class FakeModel:
    """A lightweight fake embedding model."""

    max_seq_length = 256
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.last_texts = None
        self.last_batch_size = None
        self.last_show_progress_bar = None

    def get_embedding_dimension(self):
        return 384

    def encode(
        self,
        sentences,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        if isinstance(sentences, str):
            texts = [sentences]
            single_input = True
        else:
            texts = list(sentences)
            single_input = False

        self.last_texts = texts
        self.last_batch_size = batch_size
        self.last_show_progress_bar = show_progress_bar

        vectors = []

        for index, _ in enumerate(texts):
            vector = np.full(
                384,
                fill_value=float(index + 1),
                dtype=np.float32,
            )

            vector /= np.linalg.norm(vector)
            vectors.append(vector)

        if single_input:
            return vectors[0]

        if not vectors:
            return np.empty((0, 384), dtype=np.float32)

        return np.stack(vectors)


def make_embedder():
    embedder = TextEmbedder.__new__(TextEmbedder)
    embedder.model = FakeModel()
    embedder.dimension = 384
    embedder.model_name = "fake-model"
    return embedder


def make_window(
    window_id,
    text,
    parent_chunk_id="paper-1:0:sentence-token:0",
    window_index=0,
):
    return EmbeddingWindow(
        window_id=window_id,
        parent_chunk_id=parent_chunk_id,
        paper_id="paper-1",
        split="train",
        section_index=0,
        section_name="Introduction",
        window_index=window_index,
        text=text,
        start_char=0,
        end_char=len(text),
        token_start=0,
        token_end=len(text.split()),
        token_count=len(text.split()) + 2,
    )


def test_count_includes_special_tokens():
    embedder = make_embedder()

    assert embedder.count("hello world") == 4


def test_count_empty_text():
    embedder = make_embedder()

    assert embedder.count("") == 2


def test_max_seq_length():
    embedder = make_embedder()

    assert embedder.max_seq_length == 256


def test_count_does_not_truncate():
    embedder = make_embedder()

    text = "word " * 500

    assert embedder.count(text) == 502


def test_count_requires_string():
    embedder = make_embedder()

    with pytest.raises(TypeError):
        embedder.count(123)


def test_encode_windows_shape_and_dtype():
    embedder = make_embedder()

    windows = [
        make_window("window-0", "hello world"),
        make_window("window-1", "another window"),
    ]

    embeddings = embedder.encode_windows(
        windows,
        show_progress_bar=False,
    )

    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32


def test_encode_windows_preserves_input_order():
    embedder = make_embedder()

    windows = [
        make_window("window-0", "first text"),
        make_window("window-1", "second text"),
        make_window("window-2", "third text"),
    ]

    embedder.encode_windows(
        windows,
        show_progress_bar=False,
    )

    assert embedder.model.last_texts == [
        "first text",
        "second text",
        "third text",
    ]


def test_encode_windows_passes_batch_configuration():
    embedder = make_embedder()

    windows = [
        make_window("window-0", "hello world"),
    ]

    embedder.encode_windows(
        windows,
        batch_size=8,
        show_progress_bar=True,
    )

    assert embedder.model.last_batch_size == 8
    assert embedder.model.last_show_progress_bar is True


def test_encode_windows_normalized():
    embedder = make_embedder()

    windows = [
        make_window("window-0", "hello world"),
        make_window("window-1", "another window"),
    ]

    embeddings = embedder.encode_windows(
        windows,
        show_progress_bar=False,
    )

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-6)


def test_encode_windows_rejects_overlength():
    embedder = make_embedder()

    text = "word " * 255

    window = make_window(
        "window-too-long",
        text,
    )

    with pytest.raises(ValueError, match="exceeds model maximum length"):
        embedder.encode_windows(
            [window],
            show_progress_bar=False,
        )


def test_encode_windows_rejects_token_count_mismatch():
    embedder = make_embedder()

    window = make_window(
        "window-0",
        "hello world",
    )

    window.token_count = 10

    with pytest.raises(ValueError, match="Token count mismatch"):
        embedder.encode_windows(
            [window],
            show_progress_bar=False,
        )


def test_encode_windows_rejects_empty_text():
    embedder = make_embedder()

    window = make_window(
        "window-0",
        "   ",
    )

    with pytest.raises(ValueError, match="is empty"):
        embedder.encode_windows(
            [window],
            show_progress_bar=False,
        )


def test_encode_windows_empty_input():
    embedder = make_embedder()

    embeddings = embedder.encode_windows(
        [],
        show_progress_bar=False,
    )

    assert embeddings.shape == (0, 384)
    assert embeddings.dtype == np.float32


def test_encode_windows_invalid_batch_size():
    embedder = make_embedder()

    window = make_window(
        "window-0",
        "hello world",
    )

    with pytest.raises(ValueError, match="batch_size"):
        embedder.encode_windows(
            [window],
            batch_size=0,
            show_progress_bar=False,
        )


def test_encode_documents_validates_output_shape():
    embedder = make_embedder()

    embeddings = embedder.encode_documents(
        ["first text", "second text"],
    )

    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32


def test_encode_documents_empty_input():
    embedder = make_embedder()

    embeddings = embedder.encode_documents([])

    assert embeddings.shape == (0, 384)
    assert embeddings.dtype == np.float32


def test_resolve_embed_device_explicit_and_env_precedence(monkeypatch):
    monkeypatch.setenv("PAPERPILOT_EMBED_DEVICE", "mps")
    assert resolve_embed_device("cpu") == "cpu"
    assert resolve_embed_device("  cuda:1  ") == "cuda:1"

    assert resolve_embed_device(None) == "mps"
    assert resolve_embed_device("auto") == "mps"

    monkeypatch.setenv("PAPERPILOT_EMBED_DEVICE", "  AUTO ")
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_embed_device() == "cuda"


def test_resolve_embed_device_mps_cpu_and_probe_fallback(monkeypatch):
    monkeypatch.delenv("PAPERPILOT_EMBED_DEVICE", raising=False)

    fake_mps_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_mps_torch)
    assert resolve_embed_device() == "mps"

    fake_cpu_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)
    assert resolve_embed_device() == "cpu"

    broken_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: (_ for _ in ()).throw(RuntimeError("boom"))),
        backends=SimpleNamespace(mps=None),
    )
    monkeypatch.setitem(sys.modules, "torch", broken_torch)
    assert resolve_embed_device() == "cpu"


def test_text_embedder_init_uses_resolved_device_and_rlock(monkeypatch):
    fake_model = FakeModel()
    constructor = Mock(return_value=fake_model)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=constructor),
    )
    monkeypatch.setenv("PAPERPILOT_EMBED_DEVICE", "mps")

    embedder = TextEmbedder(model_name="custom-model")

    assert embedder.device == "mps"
    assert isinstance(embedder._query_lock, type(RLock()))
    constructor.assert_called_once_with("custom-model", device="mps")


def test_text_embedder_rlock_reentrancy_and_concurrent_safety():
    embedder = make_embedder()
    embedder._query_lock = RLock()

    windows = [
        make_window("window-0", "hello world"),
        make_window("window-1", "another window"),
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(embedder.encode_windows, windows, 2, False)
            for _ in range(4)
        ] + [
            pool.submit(embedder.encode_query, f"query {i}")
            for i in range(4)
        ] + [
            pool.submit(embedder.encode_documents, ["doc a", "doc b"])
            for _ in range(4)
        ]
        for future in futures:
            result = future.result(timeout=5)
            assert result.dtype == np.float32


def test_retrieval_config_canonical_and_readonly_resolution(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_QUERY_PREFIX", raising=False)
    monkeypatch.delenv("EMBEDDING_MAX_SEQ_LENGTH", raising=False)
    monkeypatch.delenv("RERANKER_ENABLED", raising=False)
    monkeypatch.delenv("RERANKER_MODEL", raising=False)

    cfg = RetrievalConfig(_env_file=None)
    assert cfg.embedding_model == DEFAULT_MODEL_NAME
    assert cfg.embedding_query_prefix is None
    assert cfg.embedding_max_seq_length is None
    assert cfg.reranker_enabled is False
    assert cfg.reranker_model == "BAAI/bge-reranker-base"
    assert cfg.reranker_top_n == 25
    assert cfg.reranker_batch_size == 16
    assert cfg.reranker_allow_fallback is False

    assert (
        canonical_embed_model_name("  all-MiniLM-L6-v2 ")
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert (
        canonical_embed_model_name("sentence-transformers/all-MiniLM-L6-v2")
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert canonical_embed_model_name(" fake-model ") == "fake-model"
    assert canonical_embed_model_name("fake-model") != canonical_embed_model_name(
        "another-model"
    )

    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    monkeypatch.setenv("EMBEDDING_QUERY_PREFIX", "Represent this sentence: ")
    monkeypatch.setenv("EMBEDDING_MAX_SEQ_LENGTH", "512")
    monkeypatch.setenv("RERANKER_ENABLED", "true")
    monkeypatch.setenv("RERANKER_TOP_N", "30")

    env_cfg = RetrievalConfig(_env_file=None)
    assert env_cfg.embedding_model == "BAAI/bge-base-en-v1.5"
    # Trailing space on query prefix must be preserved
    assert env_cfg.embedding_query_prefix == "Represent this sentence: "
    assert env_cfg.embedding_max_seq_length == 512
    assert env_cfg.reranker_enabled is True
    assert env_cfg.reranker_top_n == 30

    # resolve_embed_model_name must not load sentence_transformers
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    assert resolve_embed_model_name() == "BAAI/bge-base-en-v1.5"
    assert resolve_embed_model_name("  Snowflake/snowflake-arctic-embed-m-v1.5  ") == (
        "Snowflake/snowflake-arctic-embed-m-v1.5"
    )


@pytest.mark.parametrize(
    ("model_name", "expected_prefix"),
    [
        ("BAAI/bge-base-en-v1.5", DEFAULT_QUERY_PREFIXES["BAAI/bge-base-en-v1.5"]),
        (
            "Snowflake/snowflake-arctic-embed-m-v1.5",
            DEFAULT_QUERY_PREFIXES["Snowflake/snowflake-arctic-embed-m-v1.5"],
        ),
        ("intfloat/e5-base-v2", "query: "),
        ("sentence-transformers/all-MiniLM-L6-v2", ""),
        ("custom-model", ""),
    ],
)
def test_text_embedder_query_prefixes_and_env_isolation(
    monkeypatch, tmp_path, model_name, expected_prefix
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PAPERPILOT_EMBED_DEVICE", "cpu")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    monkeypatch.setenv("EMBEDDING_QUERY_PREFIX", "ENV_PREFIX: ")
    monkeypatch.setenv("EMBEDDING_MAX_SEQ_LENGTH", "512")

    created_models = []

    def make_model(name, device=None):
        model = FakeModel()
        model.max_seq_length = 256
        created_models.append((name, device, model))
        return model

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=make_model),
    )

    # Explicit different model_name must NOT be polluted by EMBEDDING_QUERY_PREFIX / EMBEDDING_MAX_SEQ_LENGTH
    explicit_embedder = TextEmbedder(model_name=model_name)
    assert explicit_embedder.query_prefix == expected_prefix
    assert explicit_embedder.max_seq_length == 256

    # Empty query must raise BEFORE applying prefix
    with pytest.raises(ValueError, match="Query cannot be empty"):
        explicit_embedder.encode_query("   ")

    explicit_embedder.encode_query("what is the metric?")
    assert explicit_embedder.model.last_texts == [
        f"{expected_prefix}what is the metric?"
    ]

    # Document and window encoding must NOT apply query prefix
    explicit_embedder.encode_documents(["passage body"])
    assert explicit_embedder.model.last_texts == ["passage body"]

    window = make_window("window-0", "window body")
    explicit_embedder.encode_windows([window], show_progress_bar=False)
    assert explicit_embedder.model.last_texts == ["window body"]

    # Zero-arg TextEmbedder picks up active env config (model, prefix, max_seq_length)
    configured_embedder = TextEmbedder()
    assert configured_embedder.model_name == "BAAI/bge-large-en-v1.5"
    assert configured_embedder.max_seq_length == 512
    assert configured_embedder.query_prefix == "ENV_PREFIX: "
    configured_embedder.encode_query("hello")
    assert configured_embedder.model.last_texts == ["ENV_PREFIX: hello"]

    # Explicit query_prefix="" forces empty prefix even for BGE
    no_prefix_embedder = TextEmbedder(
        model_name="BAAI/bge-base-en-v1.5",
        query_prefix="",
        max_seq_length=512,
    )
    assert no_prefix_embedder.max_seq_length == 512
    no_prefix_embedder.encode_query("hello")
    assert no_prefix_embedder.model.last_texts == ["hello"]
