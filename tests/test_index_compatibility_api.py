import json
import re
import time
from shutil import rmtree
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from paper_rag.api import main as api
from paper_rag.api.main import QA_ERROR_HEADER, create_app
from paper_rag.data.paper_library import PaperLibrary
from paper_rag.generation.config import LLMConfig
from paper_rag.retrieval.config import RetrievalConfig


class _FakeTokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, *, add_special_tokens, **kwargs):
        offsets = [word.span() for word in re.finditer(r"\S+", text)]
        ids = list(range(1, len(offsets) + 1))
        return {
            "input_ids": [101, *ids, 102] if add_special_tokens else ids,
            "offset_mapping": offsets,
        }


def _make_embedder(model_name: str, *, max_seq_length: int = 128, dimension: int = 2) -> Mock:
    embedder = Mock(
        model=SimpleNamespace(tokenizer=_FakeTokenizer()),
        model_name=model_name,
        max_seq_length=max_seq_length,
        dimension=dimension,
    )
    embedder.count.side_effect = lambda text: len(text.split()) + 2
    embedder.encode_windows.side_effect = lambda windows, **kwargs: np.tile(
        [1.0] + [0.0] * (dimension - 1), (len(windows), 1)
    ).astype(np.float32)
    embedder.encode_query.return_value = np.array(
        [1.0] + [0.0] * (dimension - 1), dtype=np.float32
    )
    return embedder


def _model_response(**payload):
    message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
        model="fixture-model",
    )


def _make_pdf(name: str, *pages: str) -> bytes:
    with pymupdf.open() as document:
        document.set_metadata({"title": name})
        document.new_page()
        for text in pages:
            document.new_page().insert_text((72, 72), text)
        return document.tobytes()


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in raw.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _wait_ready(client: TestClient, paper_id: str) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        job = client.get(f"/paper-imports/{paper_id}").raise_for_status().json()
        if job["status"] == "ready":
            return
        assert job["status"] != "failed", job
        time.sleep(0.02)
    raise AssertionError(f"Import job for {paper_id} did not become ready in time")


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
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
    if hasattr(api, "RetrievalConfig"):
        monkeypatch.setattr(api, "RetrievalConfig", lambda: isolated)


@pytest.fixture
def compat_env(tmp_path, monkeypatch):
    state = {
        "retrieval": RetrievalConfig(_env_file=None),
        "max_seq_length": 128,
        "dimension": 2,
    }
    embedder_calls: list[dict] = []

    def make_embedder(**kwargs):
        embedder_calls.append(dict(kwargs))
        return _make_embedder(
            state["retrieval"].embedding_model,
            max_seq_length=state["max_seq_length"],
            dimension=state["dimension"],
        )

    llm_config = LLMConfig(
        api_key="fixture",
        base_url="http://127.0.0.1:8012/v1",
        model="openai/gpt-oss-120b",
        _env_file=None,
    )
    provider = Mock()
    provider.models.list.return_value = SimpleNamespace(data=[])

    def get_retrieval_config():
        return state["retrieval"]

    monkeypatch.setattr(api, "TextEmbedder", make_embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", make_embedder)
    monkeypatch.setattr("paper_rag.retrieval.config.RetrievalConfig", get_retrieval_config)
    monkeypatch.setattr(api, "RetrievalConfig", get_retrieval_config, raising=False)
    monkeypatch.setattr(api, "LLMConfig", lambda: llm_config)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", lambda **kw: provider)
    monkeypatch.setattr(
        api,
        "PromptTokenCounter",
        lambda model: SimpleNamespace(count=lambda text: len(text.split())),
    )

    db_path = tmp_path / "library.db"
    app = create_app(
        db_path,
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=True,
    )
    with TestClient(app) as client:
        yield {
            "client": client,
            "app": app,
            "db_path": db_path,
            "state": state,
            "provider": provider,
            "embedder_calls": embedder_calls,
        }


def test_model_and_health_preserve_exact_json_keys_with_retrieval_config(compat_env):
    client = compat_env["client"]
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="BAAI/bge-base-en-v1.5",
        reranker_enabled=True,
        _env_file=None,
    )

    model_res = client.get("/model")
    assert model_res.status_code == 200
    assert model_res.json() == {
        "name": "openai/gpt-oss-120b",
        "connection": "loopback",
    }

    health_res = client.get("/model/health")
    assert health_res.status_code == 200
    assert health_res.json() == {
        "ready": True,
        "status": "ready",
        "model": {"name": "openai/gpt-oss-120b", "connection": "loopback"},
        "detail": "模型服务已就绪",
        "hint": None,
    }


def test_papers_expose_index_compatibility_for_model_seq_length_archived_and_missing(
    compat_env,
):
    client = compat_env["client"]
    pdf = _make_pdf("Compat Study", "The study enrolled 28 participants.")
    uploaded = client.post("/papers", files={"file": ("compat.pdf", pdf)})
    assert uploaded.status_code == 201, uploaded.text
    paper_id = uploaded.json()["paper"]["paper_id"]

    # Compatible default model
    listed = client.get("/papers").raise_for_status().json()
    assert len(listed) == 1
    assert listed[0]["status"] == "ready"
    assert listed[0]["needs_reindex"] is False
    assert listed[0]["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert "active_embedding_model" not in listed[0]

    # Known HF short alias stays compatible
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="all-MiniLM-L6-v2",
        _env_file=None,
    )
    alias_item = client.get(f"/papers/{paper_id}").raise_for_status().json()
    assert alias_item["needs_reindex"] is False
    assert "active_embedding_model" not in alias_item

    # Active embedding model mismatch
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="BAAI/bge-base-en-v1.5",
        _env_file=None,
    )
    mismatched_list = client.get("/papers").raise_for_status().json()
    assert mismatched_list[0]["status"] == "ready"
    assert mismatched_list[0]["needs_reindex"] is True
    assert (
        mismatched_list[0]["embedding_model"]
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert mismatched_list[0]["active_embedding_model"] == "BAAI/bge-base-en-v1.5"
    mismatched_detail = client.get(f"/papers/{paper_id}").raise_for_status().json()
    assert mismatched_detail == mismatched_list[0]

    # Active max_seq_length mismatch on same model
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_max_seq_length=512,
        _env_file=None,
    )
    seq_mismatch = client.get(f"/papers/{paper_id}").raise_for_status().json()
    assert seq_mismatch["status"] == "ready"
    assert seq_mismatch["needs_reindex"] is True
    assert seq_mismatch["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert (
        seq_mismatch["active_embedding_model"]
        == "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Archived vs ready semantics
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="BAAI/bge-base-en-v1.5",
        _env_file=None,
    )
    archived = client.post(f"/papers/{paper_id}/archive").raise_for_status().json()
    assert archived["status"] == "archived"
    assert archived["needs_reindex"] is True
    assert archived["active_embedding_model"] == "BAAI/bge-base-en-v1.5"
    assert client.get("/papers").raise_for_status().json() == []
    with_archived = client.get("/papers?include_archived=true").raise_for_status().json()
    assert len(with_archived) == 1
    assert with_archived[0]["status"] == "archived"
    assert with_archived[0]["needs_reindex"] is True

    restored = client.post(f"/papers/{paper_id}/restore").raise_for_status().json()
    assert restored["status"] == "ready"
    assert restored["needs_reindex"] is True

    # Missing index -> unavailable (needs_reindex=False, embedding_model=None)
    library = PaperLibrary(compat_env["db_path"])
    record = next(p for p in library.list_papers() if p.paper_id == paper_id)
    rmtree(record.index_dir)
    unavailable = client.get(f"/papers/{paper_id}").raise_for_status().json()
    assert unavailable["status"] == "unavailable"
    assert unavailable["needs_reindex"] is False
    assert unavailable["embedding_model"] is None
    assert "active_embedding_model" not in unavailable


def test_ask_and_stream_return_409_mismatch_then_succeed_after_reindex(compat_env):
    client = compat_env["client"]
    provider = compat_env["provider"]
    pdf = _make_pdf("Reindex Study", "The study enrolled 28 participants.")
    paper_id = (
        client.post("/papers", files={"file": ("reindex.pdf", pdf)})
        .raise_for_status()
        .json()["paper"]["paper_id"]
    )

    # Switch to new embedding model without reindexing yet
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="BAAI/bge-base-en-v1.5",
        _env_file=None,
    )
    compat_env["state"]["max_seq_length"] = 512

    ask_err = client.post(
        "/ask",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert ask_err.status_code == 409
    assert ask_err.headers[QA_ERROR_HEADER] == "index_model_mismatch"
    assert "需重建索引" in ask_err.json()["detail"]

    stream_err = client.post(
        "/ask/stream",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert stream_err.status_code == 200
    err_events = _parse_sse(stream_err.text)
    [(_, payload)] = [(name, data) for name, data in err_events if name == "error"]
    assert payload["status"] == 409
    assert payload["code"] == "index_model_mismatch"
    assert "需重建索引" in payload["detail"]

    # Trigger reindex and wait for completion
    reindexed = client.post(f"/papers/{paper_id}/reindex")
    assert reindexed.status_code == 202
    _wait_ready(client, paper_id)

    updated = client.get(f"/papers/{paper_id}").raise_for_status().json()
    assert updated["status"] == "ready"
    assert updated["needs_reindex"] is False
    assert updated["embedding_model"] == "BAAI/bge-base-en-v1.5"
    assert "active_embedding_model" not in updated

    provider.chat.completions.create.return_value = _model_response(
        claims=[
            {
                "text": "There were 28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )
    ok_ask = client.post(
        "/ask",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert ok_ask.status_code == 200, ok_ask.text
    assert ok_ask.json()["answerable"] is True

    ok_stream = client.post(
        "/ask/stream",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert ok_stream.status_code == 200
    [(_, result)] = [
        (name, data) for name, data in _parse_sse(ok_stream.text) if name == "result"
    ]
    assert result["answerable"] is True


def test_runtime_get_embedder_invalidates_and_clears_retriever_cache_on_config_change(
    compat_env, monkeypatch
):
    client = compat_env["client"]
    provider = compat_env["provider"]
    provider.chat.completions.create.return_value = _model_response(
        claims=[
            {
                "text": "There were 28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )

    real_from_store = api.PaperRetriever.from_store
    from_store_calls: list[tuple[int, dict]] = []

    def tracking_from_store(*args, **kwargs):
        from_store_calls.append((len(args), dict(kwargs)))
        return real_from_store(*args, **kwargs)

    monkeypatch.setattr(api.PaperRetriever, "from_store", tracking_from_store)

    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="model-a",
        _env_file=None,
    )
    pdf = _make_pdf("Cache Reset Study", "The study enrolled 28 participants.")
    paper_id = (
        client.post("/papers", files={"file": ("cache.pdf", pdf)})
        .raise_for_status()
        .json()["paper"]["paper_id"]
    )
    compat_env["embedder_calls"].clear()

    # Two requests with identical RetrievalConfig reuse embedder and retriever cache
    assert (
        client.post(
            "/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}
        ).status_code
        == 200
    )
    assert compat_env["embedder_calls"] == [{}]
    assert from_store_calls == [(2, {"show_progress_bar": False})]

    # Changing RetrievalConfig instantiates new zero-arg TextEmbedder() and clears retriever_cache
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="model-b",
        _env_file=None,
    )
    mismatch = client.post(
        "/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}
    )
    assert mismatch.status_code == 409
    assert compat_env["embedder_calls"] == [{}, {}]

    # Switching back to model-a proves retriever_cache was cleared during the config swap
    compat_env["state"]["retrieval"] = RetrievalConfig(
        embedding_model="model-a",
        _env_file=None,
    )
    assert (
        client.post(
            "/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}
        ).status_code
        == 200
    )
    assert compat_env["embedder_calls"] == [{}, {}, {}]
    assert from_store_calls == [
        (2, {"show_progress_bar": False}),
        (2, {"show_progress_bar": False}),
        (2, {"show_progress_bar": False}),
    ]


def test_reranker_enabled_reranks_top_n_before_context_packing(compat_env, monkeypatch):
    client = compat_env["client"]
    provider = compat_env["provider"]

    predicted_batches: list[list[tuple[str, str]]] = []
    cross_encoder_inits: list[tuple[str, dict]] = []

    class _FakeCrossEncoder:
        def __init__(self, model_name: str, **kwargs) -> None:
            cross_encoder_inits.append((model_name, dict(kwargs)))

        def predict(self, pairs, *, batch_size: int = 16, show_progress_bar: bool = False):
            predicted_batches.append(list(pairs))
            # Promote the beta chunk (42 participants) above alpha (28 participants)
            return np.array(
                [10.0 if "42 participants" in text else -5.0 for _q, text in pairs],
                dtype=np.float32,
            )

    monkeypatch.setattr("sentence_transformers.CrossEncoder", _FakeCrossEncoder)

    pdf = _make_pdf(
        "Rerank Study",
        "How many participants in the alpha study: 28 participants.",
        "beta cohort enrolled 42 participants.",
        "gamma appendix: 99 unrelated items.",
    )
    paper_id = (
        client.post("/papers", files={"file": ("rerank.pdf", pdf)})
        .raise_for_status()
        .json()["paper"]["paper_id"]
    )

    compat_env["state"]["retrieval"] = RetrievalConfig(
        reranker_enabled=True,
        reranker_model="BAAI/bge-reranker-base",
        reranker_top_n=2,
        reranker_batch_size=8,
        reranker_allow_fallback=False,
        _env_file=None,
    )

    captured_prompts: list[str] = []

    def complete(**kwargs):
        user_prompt = kwargs["messages"][1]["content"]
        captured_prompts.append(user_prompt)
        match = re.search(
            r"(?m)^\[(E\d+)\][^\n]+\nbeta cohort enrolled 42 participants\.",
            user_prompt,
        )
        assert match is not None
        return _model_response(
            claims=[
                {
                    "text": "The beta study had 42 participants.",
                    "citations": [{"evidence_id": match[1], "quote": "42 participants"}],
                }
            ]
        )

    provider.chat.completions.create.side_effect = complete

    res = client.post(
        "/ask",
        json={
            "question": "How many participants in the alpha study?",
            "paper_ids": [paper_id],
        },
    )
    assert res.status_code == 200, res.text
    assert len(cross_encoder_inits) == 1
    assert cross_encoder_inits[0][0] == "BAAI/bge-reranker-base"
    assert len(predicted_batches) == 1
    assert len(predicted_batches[0]) == 2  # reranker_top_n=2 respected
    # Beta chunk was promoted to [E1] before ContextBudget packing
    assert "[E1]" in captured_prompts[0]
    first_block = captured_prompts[0].split("[E1]", 1)[1].split("[E2]", 1)[0]
    assert "42 participants" in first_block
    assert res.json()["citations"][0]["text"] == "beta cohort enrolled 42 participants."


def test_reranker_unavailable_error_and_allow_fallback_behavior(compat_env, monkeypatch):
    client = compat_env["client"]
    provider = compat_env["provider"]
    provider.chat.completions.create.return_value = _model_response(
        claims=[
            {
                "text": "There were 28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )

    pdf = _make_pdf("Fallback Study", "The study enrolled 28 participants.")
    paper_id = (
        client.post("/papers", files={"file": ("fallback.pdf", pdf)})
        .raise_for_status()
        .json()["paper"]["paper_id"]
    )

    def broken_cross_encoder(*args, **kwargs):
        raise OSError("offline cache missing")

    monkeypatch.setattr("sentence_transformers.CrossEncoder", broken_cross_encoder)

    # 1. allow_fallback=False -> 503 + X-PaperPilot-Error: reranker_unavailable & SSE error
    compat_env["state"]["retrieval"] = RetrievalConfig(
        reranker_enabled=True,
        reranker_allow_fallback=False,
        _env_file=None,
    )
    ask_fail = client.post(
        "/ask",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert ask_fail.status_code == 503
    assert ask_fail.headers[QA_ERROR_HEADER] == "reranker_unavailable"

    stream_fail = client.post(
        "/ask/stream",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert stream_fail.status_code == 200
    [(_, err_payload)] = [
        (name, data) for name, data in _parse_sse(stream_fail.text) if name == "error"
    ]
    assert err_payload["status"] == 503
    assert err_payload["code"] == "reranker_unavailable"

    # 2. allow_fallback=True (init failure) -> degrades gracefully to un-reranked RRF
    compat_env["state"]["retrieval"] = RetrievalConfig(
        reranker_enabled=True,
        reranker_allow_fallback=True,
        _env_file=None,
    )
    ask_ok = client.post(
        "/ask",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert ask_ok.status_code == 200, ask_ok.text
    assert ask_ok.json()["answerable"] is True

    # 3. allow_fallback=True (runtime predict failure) -> degrades gracefully
    class _PredictFailCrossEncoder:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def predict(self, pairs, **kwargs):
            raise RuntimeError("inference failed")

    monkeypatch.setattr("sentence_transformers.CrossEncoder", _PredictFailCrossEncoder)
    compat_env["state"]["retrieval"] = RetrievalConfig(
        reranker_enabled=True,
        reranker_model="BAAI/bge-reranker-large",
        reranker_allow_fallback=True,
        _env_file=None,
    )
    stream_ok = client.post(
        "/ask/stream",
        json={"question": "How many participants?", "paper_ids": [paper_id]},
    )
    assert stream_ok.status_code == 200
    [(_, res_payload)] = [
        (name, data) for name, data in _parse_sse(stream_ok.text) if name == "result"
    ]
    assert res_payload["answerable"] is True
