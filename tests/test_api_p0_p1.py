import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from shutil import rmtree
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError

from paper_rag.api import main as api
from paper_rag.api.main import create_app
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


def _model_response(**payload):
    message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
        model="fixture-model",
    )


def _make_pdf(name: str, evidence: str, *, extra_pages: tuple[str, ...] = ()) -> bytes:
    with pymupdf.open() as document:
        document.set_metadata({"title": name})
        document.new_page()
        document.new_page().insert_text((72, 72), evidence)
        for page_text in extra_pages:
            document.new_page().insert_text((72, 72), page_text)
        return document.tobytes()


def _upload_pdf(client: TestClient, name: str, evidence: str) -> tuple[str, bytes]:
    pdf = _make_pdf(name, evidence)
    response = client.post("/papers", files={"file": (f"{name}.pdf", pdf)})
    assert response.status_code == 201, response.text
    return response.json()["paper"]["paper_id"], pdf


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


@pytest.fixture(autouse=True)
def _isolate_retrieval_config(monkeypatch):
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
def api_env(tmp_path, monkeypatch):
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
    monkeypatch.setattr(api, "TextEmbedder", lambda **kwargs: embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: embedder)

    config = LLMConfig(
        api_key="fixture",
        base_url="http://127.0.0.1:8012/v1",
        model="openai/gpt-oss-120b",
        _env_file=None,
    )
    providers: list[Mock] = []

    def make_provider(**kwargs):
        provider = Mock()
        provider.models.list.return_value = SimpleNamespace(data=[])
        providers.append(provider)
        return provider

    token_counter_calls: list[str] = []

    def make_counter(model: str):
        token_counter_calls.append(model)
        return SimpleNamespace(count=lambda text: len(text.split()))

    monkeypatch.setattr(api, "LLMConfig", lambda: config)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", make_provider)
    monkeypatch.setattr(api, "PromptTokenCounter", make_counter)

    db_path = tmp_path / "library.db"
    index_root = tmp_path / "indexes"
    upload_root = tmp_path / "pdfs"
    app = create_app(db_path, index_root, upload_root)
    with TestClient(app) as client:
        yield {
            "client": client,
            "app": app,
            "db_path": db_path,
            "index_root": index_root,
            "upload_root": upload_root,
            "providers": providers,
            "token_counter_calls": token_counter_calls,
            "base_config": config,
        }


def test_ask_stream_emits_ordered_stages_and_result_and_follow_up(api_env):
    client = api_env["client"]
    paper_id, _ = _upload_pdf(client, "Stream Study", "The study enrolled 28 participants.")

    def complete(**kwargs):
        system = kwargs["messages"][0]["content"]
        if system.startswith("Rewrite the follow-up"):
            return _model_response(question="Stream Study 有多少名参与者？")
        if system.startswith(("Turn the question", "Rewrite the input question")):
            return _model_response(query="study participant count")
        return _model_response(
            claims=[
                {
                    "text": "该研究共有 28 名参与者。",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                }
            ]
        )

    # Trigger provider creation via /model/health first
    health = client.get("/model/health")
    assert health.status_code == 200
    created_provider = api_env["providers"][0]
    created_provider.chat.completions.create.side_effect = complete

    res = client.post(
        "/ask/stream",
        json={
            "question": "这项研究有多少名参与者？",
            "paper_ids": [paper_id],
            "save_to_history": True,
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert res.headers["cache-control"] == "no-cache"
    assert res.headers["x-accel-buffering"] == "no"

    events = _parse_sse(res.text)
    stages = [data["stage"] for name, data in events if name == "stage"]
    assert stages == ["翻译查询", "检索 1 篇论文", "生成回答", "核对原文引文与数值"]
    assert [data["index"] for name, data in events if name == "stage"] == [1, 2, 3, 4]
    [(res_name, result)] = [(name, data) for name, data in events if name == "result"]
    assert res_name == "result"
    assert result["answerable"] is True
    assert result["answer"] == "该研究共有 28 名参与者。"
    assert result["history_id"] is not None

    # Follow-up SSE adds 解析追问 at the front
    follow = client.post(
        "/ask/stream",
        json={
            "question": "那它具体多少人？",
            "paper_ids": [paper_id],
            "follow_up_to": result["history_id"],
        },
    )
    assert follow.status_code == 200
    follow_events = _parse_sse(follow.text)
    follow_stages = [data["stage"] for name, data in follow_events if name == "stage"]
    assert follow_stages == [
        "解析追问",
        "翻译查询",
        "检索 1 篇论文",
        "生成回答",
        "核对原文引文与数值",
    ]


def test_ask_stream_comparison_recheck_normalizes_stage_count_without_duplicates(
    api_env, monkeypatch
):
    client = api_env["client"]
    mlx_config = api_env["base_config"].model_copy(update={"api_mode": "mlx"})
    monkeypatch.setattr(api, "LLMConfig", lambda: mlx_config)

    first, _ = _upload_pdf(client, "Paper 1", "The study enrolled 28 participants.")
    second, _ = _upload_pdf(client, "Paper 2", "The study enrolled 16 participants.")

    def complete(**kwargs):
        system, prompt = (message["content"] for message in kwargs["messages"])
        if system.startswith(("Turn the question", "Rewrite the input question")):
            return _model_response(query="study participant count")
        evidence = [
            (quote, match[1])
            for quote in (
                "The study enrolled 28 participants.",
                "The study enrolled 16 participants.",
            )
            if (
                match := re.search(
                    r"(?m)^\[(E\d+)\][^\n]+\n" + re.escape(quote), prompt
                )
            )
        ]
        if len(evidence) == 2:
            # Ambiguous merged claim triggers recheck() in mlx mode
            return _model_response(
                claims=[
                    {
                        "text": "两篇各有28人和37人。",
                        "citations": [
                            {"evidence_id": eid, "quote": quote}
                            for quote, eid in evidence
                        ],
                    }
                ]
            )
        ((quote, eid),) = evidence
        return _model_response(
            claims=[
                {
                    "text": "共有28人。" if "28" in quote else "共有16人。",
                    "citations": [{"evidence_id": eid, "quote": quote}],
                }
            ]
        )

    client.get("/model/health")
    provider = api_env["providers"][0]
    provider.chat.completions.create.side_effect = complete

    res = client.post(
        "/ask/stream",
        json={"question": "两篇论文各有多少名参与者？", "paper_ids": [first, second]},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    stages = [data["stage"] for name, data in events if name == "stage"]
    assert stages[:4] == ["翻译查询", "检索 2 篇论文", "生成回答", "核对原文引文与数值"]
    assert "检索 1 篇论文" not in stages
    assert all(a != b for a, b in pairwise(stages))
    [(_, result)] = [(name, data) for name, data in events if name == "result"]
    assert result["answerable"] is True
    assert "28" in result["answer"] and "16" in result["answer"]


def test_ask_stream_table_arithmetic_fast_path_and_validation_and_errors(
    api_env, monkeypatch
):
    client = api_env["client"]
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((65, 62), "Table 1: Trial results.")
        for y in (85, 110, 135, 160):
            page.draw_line((60, y), (470, y))
        for x in (60, 178, 328, 470):
            page.draw_line((x, 85), (x, 160))
        rows = (
            ("Result", "APF + MRC", "APF + MRC_S"),
            ("M", "12", "8"),
        )
        for y, row in zip((85, 110), rows, strict=True):
            for x, val in zip((65, 183, 333), row, strict=True):
                page.insert_text((x, y + 16), val)
        pdf = document.tobytes()
    paper_id = (
        client.post("/papers", files={"file": ("table.pdf", pdf)})
        .raise_for_status()
        .json()["paper"]["paper_id"]
    )

    # Pre-stream validation returns standard HTTP JSON error, not SSE
    assert (
        client.post(
            "/ask/stream", json={"question": "test", "paper_ids": ["missing"]}
        ).status_code
        == 404
    )

    # Table arithmetic fast-path emits 检索 1 篇论文 without calling LLM or PaperRetriever.from_store
    from_store_fail = Mock(side_effect=AssertionError("should not load retriever"))
    client.get("/model/health")
    provider = api_env["providers"][0]
    with monkeypatch.context() as patch:
        patch.setattr(api.PaperRetriever, "from_store", from_store_fail)
        res = client.post(
            "/ask/stream",
            json={
                "question": "表 1 中 Result 为 M，APF + MRC 和 APF + MRC_S 相差多少？",
                "paper_ids": [paper_id],
            },
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)
        assert [data["stage"] for name, data in events if name == "stage"] == [
            "检索 1 篇论文"
        ]
        [(_, result)] = [(name, data) for name, data in events if name == "result"]
        assert result["calculations"][0]["value"] == "4"
        from_store_fail.assert_not_called()
        provider.chat.completions.create.assert_not_called()

    # Runtime error emits event: error with retry_after
    request = httpx.Request("POST", "http://127.0.0.1:8012/v1/chat/completions")
    provider.chat.completions.create.side_effect = APIStatusError(
        "rate limited",
        response=httpx.Response(429, headers={"Retry-After": "12"}, request=request),
        body=None,
    )
    err_res = client.post(
        "/ask/stream",
        json={"question": "What happened?", "paper_ids": [paper_id]},
    )
    assert err_res.status_code == 200
    err_events = _parse_sse(err_res.text)
    [(_, err_payload)] = [(name, data) for name, data in err_events if name == "error"]
    assert err_payload == {
        "status": 429,
        "code": "model_rate_limited",
        "detail": "模型服务达到请求限额，请稍后重试。",
        "retry_after": "12",
    }


def test_ask_stream_disconnect_cancels_before_history_and_preserves_client(api_env):
    client = api_env["client"]
    paper_id, _ = _upload_pdf(client, "Cancel Study", "The study enrolled 28 participants.")
    client.get("/model/health")
    provider = api_env["providers"][0]

    llm_started = Event()
    release_llm = Event()

    def slow_complete(**kwargs):
        system = kwargs["messages"][0]["content"]
        if system.startswith(("Turn the question", "Rewrite the input question")):
            return _model_response(query="participant count")
        llm_started.set()
        release_llm.wait(timeout=3)
        return _model_response(
            claims=[
                {
                    "text": "共有 28 名参与者。",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                }
            ]
        )

    provider.chat.completions.create.side_effect = slow_complete

    with client.stream(
        "POST",
        "/ask/stream",
        json={
            "question": "这项研究有多少名参与者？",
            "paper_ids": [paper_id],
            "save_to_history": True,
        },
    ) as stream:
        lines = stream.iter_lines()
        first_event = next(lines)
        assert first_event == "event: stage"
        assert llm_started.wait(timeout=3)
    # Closing the stream context disconnects client -> cancel_event set
    release_llm.set()
    # Give worker thread a moment to observe cancellation
    import time

    time.sleep(0.1)
    assert client.get("/reading-history").json()["entries"] == []
    provider.close.assert_not_called()


def test_model_and_model_health_endpoints(api_env, monkeypatch):
    client = api_env["client"]

    # GET /model unchanged: returns ModelInfo, 0 upstream calls
    model_res = client.get("/model")
    assert model_res.status_code == 200
    assert model_res.headers["cache-control"] == "no-store"
    assert model_res.json() == {
        "name": "openai/gpt-oss-120b",
        "connection": "loopback",
    }
    assert api_env["providers"] == []

    # GET /model/health ready
    health_res = client.get("/model/health")
    assert health_res.status_code == 200
    assert health_res.headers["cache-control"] == "no-store"
    assert health_res.json() == {
        "ready": True,
        "status": "ready",
        "model": {"name": "openai/gpt-oss-120b", "connection": "loopback"},
        "detail": "模型服务已就绪",
        "hint": None,
    }
    provider = api_env["providers"][0]
    provider.models.list.assert_called_once_with()
    provider.chat.completions.create.assert_not_called()

    # GET /model/health unavailable (connection refused)
    provider.models.list.side_effect = APIConnectionError(
        request=httpx.Request("GET", "http://127.0.0.1:8012/v1/models")
    )
    down_res = client.get("/model/health")
    assert down_res.status_code == 200
    down_data = down_res.json()
    assert down_data["ready"] is False
    assert down_data["status"] == "unavailable"
    assert down_data["model"] == {
        "name": "openai/gpt-oss-120b",
        "connection": "loopback",
    }
    assert "本机启动模型服务" in down_data["hint"]
    provider.chat.completions.create.assert_not_called()

    # GET /model/health unconfigured vs GET /model 503
    def broken_config():
        raise ValueError("missing config")

    monkeypatch.setattr(api, "LLMConfig", broken_config)
    assert client.get("/model").status_code == 503
    unconf = client.get("/model/health")
    assert unconf.status_code == 200
    assert unconf.headers["cache-control"] == "no-store"
    assert unconf.json()["ready"] is False
    assert unconf.json()["status"] == "unconfigured"
    assert unconf.json()["model"] is None


def test_patch_and_delete_paper_all_statuses_and_reupload(api_env):
    client = api_env["client"]
    ready_id, ready_pdf = _upload_pdf(client, "Original Ready", "Evidence one.")
    archived_id, _ = _upload_pdf(client, "Original Archived", "Evidence two.")
    unavail_id, _ = _upload_pdf(client, "Original Unavailable", "Evidence three.")

    client.post(f"/papers/{archived_id}/archive").raise_for_status()
    lib = PaperLibrary(api_env["db_path"])
    unavail_record = next(p for p in lib.list_papers() if p.paper_id == unavail_id)
    rmtree(unavail_record.index_dir)

    # PATCH validation & update across ready, archived, unavailable, 404
    assert client.patch(f"/papers/{ready_id}", json={"title": "   "}).status_code == 422
    assert (
        client.patch(f"/papers/{ready_id}", json={"title": "x" * 301}).status_code
        == 422
    )
    assert client.patch("/papers/unknown", json={"title": "Title"}).status_code == 404

    assert (
        client.patch(f"/papers/{ready_id}", json={"title": "  Fixed Ready  "})
        .raise_for_status()
        .json()["title"]
        == "Fixed Ready"
    )
    assert (
        client.patch(f"/papers/{archived_id}", json={"title": "Fixed Archived"})
        .raise_for_status()
        .json()["status"]
        == "archived"
    )
    unavail_patched = client.patch(
        f"/papers/{unavail_id}", json={"title": "Fixed Unavailable"}
    ).raise_for_status()
    assert unavail_patched.json()["status"] == "unavailable"
    assert unavail_patched.json()["title"] == "Fixed Unavailable"

    # Attach notes, reading position, bookmark, topic, topic evidence to ready_id
    client.put(f"/papers/{ready_id}/reading-position", json={"page_number": 2}).raise_for_status()
    client.put(f"/papers/{ready_id}/notebook", json={"text": "Note A", "version": 0}).raise_for_status()
    topic = client.post("/topics", json={"title": "Topic X"}).raise_for_status().json()
    client.put(f"/topics/{topic['id']}/papers", json={"paper_ids": [ready_id]}).raise_for_status()

    ready_record = next(p for p in lib.list_papers() if p.paper_id == ready_id)
    assert Path(ready_record.pdf_path).is_file()
    assert Path(ready_record.index_dir).is_dir()

    # DELETE ready, archived, unavailable, 404
    assert client.delete(f"/papers/{ready_id}").status_code == 204
    assert not Path(ready_record.pdf_path).exists()
    assert not Path(ready_record.pdf_path).parent.exists()
    assert not Path(ready_record.index_dir).exists()
    assert client.get(f"/papers/{ready_id}").status_code == 404
    assert client.get(f"/topics/{topic['id']}").raise_for_status().json()["papers"] == []

    assert client.delete(f"/papers/{archived_id}").status_code == 204
    assert client.delete(f"/papers/{unavail_id}").status_code == 204
    assert client.delete(f"/papers/{ready_id}").status_code == 404

    # Re-uploading the deleted PDF works cleanly
    reupload = client.post("/papers", files={"file": ("Reuploaded.pdf", ready_pdf)})
    assert reupload.status_code == 201
    assert reupload.json()["paper"]["paper_id"] == ready_id
    assert reupload.json()["reused_index"] is False


def test_delete_paper_returns_409_while_importing_and_does_not_block_other_deletes(
    api_env, monkeypatch
):
    client = api_env["client"]
    existing_id, _ = _upload_pdf(client, "Existing", "Evidence A.")
    incoming_pdf = _make_pdf("Incoming", "Evidence B.")

    started = Event()
    release = Event()
    real_import = api.import_paper_pdf

    def slow_import(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return real_import(*args, **kwargs)

    monkeypatch.setattr(api, "import_paper_pdf", slow_import)
    queued = client.post(
        "/paper-imports", files={"file": ("Incoming.pdf", incoming_pdf)}
    )
    assert queued.status_code == 202
    incoming_id = queued.json()["paper_id"]
    assert started.wait(timeout=3)

    try:
        # Deleting another paper while background import holds import_lock must NOT block!
        with ThreadPoolExecutor(max_workers=1) as pool:
            other_delete = pool.submit(client.delete, f"/papers/{existing_id}")
            assert other_delete.result(timeout=2).status_code == 204

        # Deleting the actively importing paper returns 409? Note: paper isn't in papers table yet until registered,
        # so let's also test reindex on a registered paper to verify 409 while indexing!
    finally:
        release.set()

    # Wait for incoming to finish, then trigger reindex and test 409 while indexing
    monkeypatch.setattr(api, "import_paper_pdf", real_import)
    import time

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get(f"/paper-imports/{incoming_id}").json()["status"] == "ready":
            break
        time.sleep(0.02)

    started.clear()
    release.clear()
    monkeypatch.setattr(api, "import_paper_pdf", slow_import)
    assert client.post(f"/papers/{incoming_id}/reindex").status_code == 202
    assert started.wait(timeout=3)
    try:
        conflict = client.delete(f"/papers/{incoming_id}")
        assert conflict.status_code == 409
    finally:
        release.set()

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get(f"/paper-imports/{incoming_id}").json()["status"] == "ready":
            break
        time.sleep(0.02)
    assert client.delete(f"/papers/{incoming_id}").status_code == 204


def test_retriever_cache_reuse_and_invalidation_hooks(api_env, monkeypatch):
    client = api_env["client"]
    paper_id, pdf = _upload_pdf(client, "Cached Paper", "The study enrolled 28 participants.")

    real_from_store = api.PaperRetriever.from_store
    from_store_calls = 0

    def counting_from_store(store, embedder, show_progress_bar=True):
        nonlocal from_store_calls
        from_store_calls += 1
        return real_from_store(store, embedder, show_progress_bar=show_progress_bar)

    monkeypatch.setattr(api.PaperRetriever, "from_store", counting_from_store)

    client.get("/model/health")
    provider = api_env["providers"][0]
    provider.chat.completions.create.return_value = _model_response(
        claims=[
            {
                "text": "There were 28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )

    # First ask loads once; second ask hits cache
    assert client.post("/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}).status_code == 200
    assert client.post("/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}).status_code == 200
    assert from_store_calls == 1

    # Archive + restore invalidates cache
    client.post(f"/papers/{paper_id}/archive").raise_for_status()
    client.post(f"/papers/{paper_id}/restore").raise_for_status()
    assert client.post("/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}).status_code == 200
    assert from_store_calls == 2

    # Reindex invalidates cache
    assert client.post(f"/papers/{paper_id}/reindex").status_code == 202
    import time

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get(f"/paper-imports/{paper_id}").json()["status"] == "ready":
            break
        time.sleep(0.02)
    assert client.post("/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}).status_code == 200
    assert from_store_calls == 3

    # Delete invalidates cache
    assert client.delete(f"/papers/{paper_id}").status_code == 204
    reupload = client.post("/papers", files={"file": ("Cached Paper.pdf", pdf)})
    assert reupload.status_code in (200, 201)
    assert client.post("/ask", json={"question": "How many participants?", "paper_ids": [paper_id]}).status_code == 200
    assert from_store_calls == 4


def test_runtime_resource_reuse_config_swap_and_lifespan_cleanup(
    tmp_path, monkeypatch
):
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
    monkeypatch.setattr(api, "TextEmbedder", lambda **kwargs: embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: embedder)

    active_config = LLMConfig(
        api_key="fixture",
        base_url="http://127.0.0.1:8012/v1",
        model="openai/gpt-oss-120b",
        _env_file=None,
    )
    providers: list[Mock] = []

    def make_provider(**kwargs):
        provider = Mock()
        provider.models.list.return_value = SimpleNamespace(data=[])
        provider.chat.completions.create.return_value = _model_response(
            claims=[
                {
                    "text": "28 participants.",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                }
            ]
        )
        providers.append(provider)
        return provider

    counter_inits: list[str] = []

    def make_counter(model: str):
        counter_inits.append(model)
        return SimpleNamespace(count=lambda text: len(text.split()))

    monkeypatch.setattr(api, "LLMConfig", lambda: active_config)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", make_provider)
    monkeypatch.setattr(api, "PromptTokenCounter", make_counter)

    # Also check get_embedder() calls TextEmbedder() without hardcoded device="cpu"
    embedder_kwargs: list[dict] = []

    def tracking_embedder(**kwargs):
        embedder_kwargs.append(kwargs)
        return embedder

    monkeypatch.setattr(api, "TextEmbedder", tracking_embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", tracking_embedder)

    app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
    )

    with TestClient(app) as client:
        paper_id, _ = _upload_pdf(client, "Reuse Paper", "The study enrolled 28 participants.")
        assert client.get("/model/health").status_code == 200
        assert client.post("/ask", json={"question": "How many?", "paper_ids": [paper_id]}).status_code == 200
        assert client.post("/ask", json={"question": "How many?", "paper_ids": [paper_id]}).status_code == 200
        assert {"device": "cpu"} not in embedder_kwargs
        assert {} in embedder_kwargs

        # Same config reuses 1 OpenAI provider & 1 PromptTokenCounter and never closes mid-flight
        assert len(providers) == 1
        assert counter_inits == ["openai/gpt-oss-120b"]
        providers[0].close.assert_not_called()

        # Config change replaces LLMClient, closes previous client, and builds new counter for new model
        active_config = active_config.model_copy(
            update={"api_mode": "mlx", "model": "mlx-community/test"}
        )
        assert client.post("/ask", json={"question": "How many?", "paper_ids": [paper_id]}).status_code == 200
        assert len(providers) == 2
        providers[0].close.assert_called_once_with()
        providers[1].close.assert_not_called()
        assert counter_inits == ["openai/gpt-oss-120b", "mlx-community/test"]

    # FastAPI lifespan shutdown closes active LLMClient even when process_imports=False
    providers[1].close.assert_called_once_with()
