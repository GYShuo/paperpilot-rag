import importlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pymupdf
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from openai import APIConnectionError

from paper_rag.api import main as api
from paper_rag.api.main import (
    QA_ERROR_HEADER,
    AskResponse,
    CitationResponse,
    LLMConfig,
    PaperRetriever,
    PromptTokenCounter,
    TextEmbedder,
    app,
    create_app,
    import_paper_pdf,
)
from paper_rag.retrieval.config import RetrievalConfig

ROUTER_MODULES: dict[str, set[tuple[str, str]]] = {
    "model": {
        ("GET", "/model"),
        ("GET", "/model/health"),
    },
    "imports": {
        ("GET", "/paper-imports"),
        ("GET", "/paper-imports/{paper_id}"),
        ("POST", "/paper-imports"),
        ("POST", "/paper-imports/{paper_id}/retry"),
    },
    "papers": {
        ("GET", "/papers"),
        ("GET", "/papers/{paper_id}"),
        ("PATCH", "/papers/{paper_id}"),
        ("DELETE", "/papers/{paper_id}"),
        ("POST", "/papers"),
        ("POST", "/papers/{paper_id}/archive"),
        ("POST", "/papers/{paper_id}/restore"),
        ("POST", "/papers/{paper_id}/reindex"),
        ("GET", "/papers/{paper_id}/pdf"),
        ("GET", "/papers/{paper_id}/pdf-location"),
    },
    "notebooks": {
        ("PUT", "/papers/{paper_id}/reading-position"),
        ("GET", "/papers/{paper_id}/notebook"),
        ("GET", "/papers/{paper_id}/notebook.md"),
        ("PUT", "/papers/{paper_id}/notebook"),
        ("DELETE", "/papers/{paper_id}/bookmarks/{bookmark_id}"),
    },
    "topics": {
        ("GET", "/topics"),
        ("POST", "/topics"),
        ("GET", "/topics/{topic_id}.md"),
        ("GET", "/topics/{topic_id}"),
        ("GET", "/topics/{topic_id}/search"),
        ("PUT", "/topics/{topic_id}"),
        ("POST", "/topics/{topic_id}/evidence/{bookmark_id}"),
        ("PUT", "/topics/{topic_id}/papers"),
        ("DELETE", "/topics/{topic_id}/papers/{paper_id}"),
        ("DELETE", "/topics/{topic_id}"),
    },
    "qa": {
        ("POST", "/reading-history/{entry_id}/bookmarks/{evidence_id}"),
        ("GET", "/reading-history"),
        ("POST", "/ask"),
        ("POST", "/ask/stream"),
    },
}

EXPECTED_MAIN_EXPORTS = (
    "create_app",
    "app",
    "QA_ERROR_HEADER",
    "PaperResponse",
    "UploadResponse",
    "ImportResponse",
    "AskRequest",
    "CitationResponse",
    "ClaimCitationResponse",
    "ClaimResponse",
    "PaperReference",
    "ModelInfo",
    "ModelHealthResponse",
    "PaperUpdate",
    "FollowUpReference",
    "TopicReference",
    "AskResponse",
    "ReadingHistoryEntry",
    "ReadingHistoryPage",
    "PaperNoteUpdate",
    "ReadingPosition",
    "BookmarkResponse",
    "NotebookResponse",
    "TopicCreate",
    "TopicEdit",
    "TopicPapers",
    "TopicEvidenceResponse",
    "TopicResponse",
    "TopicSearchHit",
    "TopicSearchPage",
    "TopicID",
    "TextEmbedder",
    "LLMConfig",
    "PromptTokenCounter",
    "PaperRetriever",
    "import_paper_pdf",
)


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


def _make_embedder() -> Mock:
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


def _model_response(**payload):
    message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
        model="fixture-model",
    )


def _make_pdf(name: str, evidence: str) -> bytes:
    with pymupdf.open() as document:
        document.set_metadata({"title": name})
        document.new_page()
        document.new_page().insert_text((72, 72), evidence)
        return document.tobytes()


def _make_table_pdf(name: str) -> bytes:
    with pymupdf.open() as document:
        document.set_metadata({"title": name})
        document.new_page().insert_text((72, 72), "Abstract.")
        page = document.new_page()
        for y in (100, 125, 150, 175):
            page.draw_line((65, y), (300, y))
        for x in (65, 170, 300):
            page.draw_line((x, 100), (x, 175))
        for y, left, right in (
            (118, "Fold", "NOINFO"),
            (142, "Dev", "112"),
            (166, "Test", "100"),
        ):
            page.insert_text((75, y), left)
            page.insert_text((180, y), right)
        page.insert_text((65, 194), "Table 2: Claim labels.")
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


def _route_signatures(routes) -> set[tuple[str, str]]:
    signatures: set[tuple[str, str]] = set()
    for route in routes:
        if isinstance(route, APIRoute):
            for method in route.methods or ():
                if method != "HEAD":
                    signatures.add((method, route.path))
        elif (original_router := getattr(route, "original_router", None)) is not None:
            signatures.update(_route_signatures(original_router.routes))
        elif (nested_routes := getattr(route, "routes", None)) is not None:
            signatures.update(_route_signatures(nested_routes))
    return signatures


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
    monkeypatch.setattr(api, "RetrievalConfig", lambda: isolated)


def test_create_app_registers_modular_routers_and_preserves_route_names(tmp_path):
    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
    )
    assert isinstance(test_app, FastAPI)

    app_routes = _route_signatures(test_app.routes)
    openapi_routes = {
        (method.upper(), path)
        for path, ops in test_app.openapi()["paths"].items()
        for method in ops
        if method.upper() != "HEAD"
    }
    for router_name, expected_routes in ROUTER_MODULES.items():
        module = importlib.import_module(f"paper_rag.api.routers.{router_name}")
        router = getattr(module, "router", None)
        assert isinstance(router, APIRouter), f"{router_name} must expose APIRouter"
        router_routes = _route_signatures(router.routes)
        assert expected_routes.issubset(router_routes)
        assert router_routes.issubset(app_routes)
        assert router_routes.issubset(openapi_routes)

    assert test_app.url_path_for("get_paper_pdf", paper_id="paper-123") == "/papers/paper-123/pdf"
    assert (
        test_app.url_path_for("show_pdf_location", paper_id="paper-123")
        == "/papers/paper-123/pdf-location"
    )


def test_main_reexports_public_symbols():
    assert isinstance(app, FastAPI)
    assert QA_ERROR_HEADER == "X-PaperPilot-Error"
    assert AskResponse is api.AskResponse
    assert CitationResponse is api.CitationResponse
    assert TextEmbedder is api.TextEmbedder
    assert LLMConfig is api.LLMConfig
    assert PromptTokenCounter is api.PromptTokenCounter
    assert PaperRetriever is api.PaperRetriever
    assert import_paper_pdf is api.import_paper_pdf

    for symbol in EXPECTED_MAIN_EXPORTS:
        assert hasattr(api, symbol), f"paper_rag.api.main missing {symbol}"


def test_main_monkeypatch_compatibility_after_create_app(tmp_path, monkeypatch):
    # Create app instances BEFORE monkeypatching paper_rag.api.main symbols
    sync_app = create_app(
        tmp_path / "sync.db",
        tmp_path / "sync_indexes",
        tmp_path / "sync_pdfs",
        process_imports=False,
    )
    worker_app = create_app(
        tmp_path / "worker.db",
        tmp_path / "worker_indexes",
        tmp_path / "worker_pdfs",
        process_imports=True,
    )

    embedder = _make_embedder()
    embedder_calls = 0

    def make_embedder(**kwargs):
        nonlocal embedder_calls
        embedder_calls += 1
        return embedder

    active_config = LLMConfig(
        api_key="fixture",
        base_url="http://127.0.0.1:8012/v1",
        model="fixture/first-model",
        _env_file=None,
    )
    def complete(**kwargs):
        system = kwargs["messages"][0]["content"]
        if system.startswith(("Turn the question", "Rewrite the input question")):
            return _model_response(query="study participant count")
        return _model_response(
            claims=[
                {
                    "text": "共有 28 名参与者。",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                }
            ]
        )

    provider = Mock()
    provider.models.list.return_value = SimpleNamespace(data=[])
    provider.chat.completions.create.side_effect = complete

    counter_models: list[str] = []

    def make_counter(model: str):
        counter_models.append(model)
        return SimpleNamespace(count=lambda text: len(text.split()))

    real_from_store = api.PaperRetriever.from_store
    from_store_calls: list[dict[str, object]] = []

    def tracked_from_store(store, active_embedder, show_progress_bar=True):
        from_store_calls.append(
            {
                "store": store,
                "embedder": active_embedder,
                "show_progress_bar": show_progress_bar,
            }
        )
        return real_from_store(store, active_embedder, show_progress_bar=show_progress_bar)

    real_import = api.import_paper_pdf
    import_calls: list[Path] = []

    def tracked_import(pdf_path, library, index_root, **kwargs):
        import_calls.append(Path(pdf_path))
        return real_import(pdf_path, library, index_root, **kwargs)

    monkeypatch.setattr(api, "TextEmbedder", make_embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", make_embedder)
    monkeypatch.setattr(api, "LLMConfig", lambda: active_config)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", lambda **kw: provider)
    monkeypatch.setattr(api, "PromptTokenCounter", make_counter)
    monkeypatch.setattr(api.PaperRetriever, "from_store", tracked_from_store)
    monkeypatch.setattr(api, "import_paper_pdf", tracked_import)

    pdf = _make_pdf("Post-Create Study", "The study enrolled 28 participants.")

    with TestClient(sync_app) as client:
        assert client.get("/model").json()["name"] == "fixture/first-model"

        uploaded = client.post("/papers", files={"file": ("study.pdf", pdf)})
        assert uploaded.status_code == 201, uploaded.text
        paper_id = uploaded.json()["paper"]["paper_id"]
        assert len(import_calls) == 1

        first_ask = client.post(
            "/ask",
            json={"question": "有多少名参与者？", "paper_ids": [paper_id]},
        )
        assert first_ask.status_code == 200, first_ask.text
        assert first_ask.json()["model"]["name"] == "fixture/first-model"
        assert embedder_calls >= 1
        assert len(from_store_calls) == 1
        assert from_store_calls[0]["show_progress_bar"] is False
        assert counter_models == ["fixture/first-model"]

        # Swap LLMConfig dynamically after requests have started
        active_config = active_config.model_copy(update={"model": "fixture/second-model"})
        assert client.get("/model").json()["name"] == "fixture/second-model"
        second_ask = client.post(
            "/ask",
            json={"question": "有多少名参与者？", "paper_ids": [paper_id]},
        )
        assert second_ask.status_code == 200, second_ask.text
        assert second_ask.json()["model"]["name"] == "fixture/second-model"
        assert counter_models == ["fixture/first-model", "fixture/second-model"]

    with TestClient(worker_app) as worker_client:
        queued = worker_client.post("/paper-imports", files={"file": ("queued.pdf", pdf)})
        assert queued.status_code == 202, queued.text
        queued_id = queued.json()["paper_id"]

        deadline = time.monotonic() + 5.0
        status = None
        while time.monotonic() < deadline:
            status = worker_client.get(f"/paper-imports/{queued_id}").json()["status"]
            if status == "ready":
                break
            time.sleep(0.02)
        assert status == "ready"
        assert len(import_calls) == 2


def test_key_router_contracts_model_papers_qa_stream_and_pdf_location(
    tmp_path, monkeypatch
):
    embedder = _make_embedder()
    monkeypatch.setattr(api, "TextEmbedder", lambda **kwargs: embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: embedder)

    config = LLMConfig(
        api_key="fixture",
        base_url="http://127.0.0.1:8012/v1",
        model="openai/gpt-oss-120b",
        _env_file=None,
    )
    provider = Mock()
    provider.models.list.return_value = SimpleNamespace(data=[])
    monkeypatch.setattr(api, "LLMConfig", lambda: config)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", lambda **kw: provider)
    monkeypatch.setattr(
        api,
        "PromptTokenCounter",
        lambda model: SimpleNamespace(count=lambda text: len(text.split())),
    )

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
    )

    with TestClient(test_app) as client:
        # 1. GET /model and GET /model/health
        model_res = client.get("/model")
        assert model_res.status_code == 200
        assert model_res.headers["cache-control"] == "no-store"
        assert model_res.json() == {
            "name": "openai/gpt-oss-120b",
            "connection": "loopback",
        }
        provider.models.list.assert_not_called()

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

        provider.models.list.side_effect = APIConnectionError(
            request=httpx.Request("GET", "http://127.0.0.1:8012/v1/models")
        )
        down_res = client.get("/model/health")
        assert down_res.status_code == 200
        assert down_res.json()["ready"] is False
        assert down_res.json()["status"] == "unavailable"

        with monkeypatch.context() as patch:
            patch.setattr(api, "LLMConfig", Mock(side_effect=ValueError("unconfigured")))
            assert client.get("/model").status_code == 503
            unconf_res = client.get("/model/health")
            assert unconf_res.status_code == 200
            assert unconf_res.json()["ready"] is False
            assert unconf_res.json()["status"] == "unconfigured"
            assert unconf_res.json()["model"] is None

        # 2. Upload table PDF, PATCH /papers/{id}, POST /ask, POST /ask/stream
        table_pdf = _make_table_pdf("Table Paper")
        upload_res = client.post("/papers", files={"file": ("table.pdf", table_pdf)})
        assert upload_res.status_code == 201, upload_res.text
        paper_id = upload_res.json()["paper"]["paper_id"]

        assert client.patch(f"/papers/{paper_id}", json={"title": "  "}).status_code == 422
        assert client.patch("/papers/missing", json={"title": "Title"}).status_code == 404
        patched = client.patch(f"/papers/{paper_id}", json={"title": "  Renamed Table Paper  "})
        assert patched.status_code == 200
        assert patched.json()["title"] == "Renamed Table Paper"

        row_text = "Table 2: Claim labels.\nFold: Dev | NOINFO: 112"

        def complete(**kwargs):
            system, prompt = (message["content"] for message in kwargs["messages"])
            if system.startswith(("Turn the question", "Rewrite the input question")):
                return _model_response(query="development set NOINFO count")
            match = re.search(r"(?m)^\[(E\d+)\][^\n]+\n" + re.escape(row_text), prompt)
            assert match is not None
            return _model_response(
                claims=[
                    {
                        "text": "开发集的 NOINFO 数量为 112。",
                        "citations": [{"evidence_id": match[1], "quote": "112"}],
                    }
                ]
            )

        provider.chat.completions.create.side_effect = complete

        ask_res = client.post(
            "/ask",
            json={"question": "开发集的 NOINFO 数量是多少？", "paper_ids": [paper_id]},
        )
        assert ask_res.status_code == 200, ask_res.text
        assert "server-timing" in ask_res.headers
        assert "index;dur=" in ask_res.headers["server-timing"]
        assert "qa;dur=" in ask_res.headers["server-timing"]
        assert "total;dur=" in ask_res.headers["server-timing"]
        ask_json = ask_res.json()
        assert ask_json["answerable"] is True
        assert ask_json["answer"] == "开发集的 NOINFO 数量为 112。"
        (citation,) = ask_json["citations"]
        assert citation["source_url"] == f"http://testserver/papers/{paper_id}/pdf#page=2"
        location_url = citation["location_url"]
        assert location_url is not None
        assert location_url.startswith(f"/papers/{paper_id}/pdf-location?")

        # 3. GET /papers/{paper_id}/pdf-location CSP & url_for + GET /papers/{paper_id}/pdf
        location_res = client.get(location_url)
        assert location_res.status_code == 200, location_res.text
        assert location_res.headers["cache-control"] == "no-store"
        assert (
            location_res.headers["content-security-policy"]
            == "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'"
        )
        assert f"/papers/{paper_id}/pdf#page=2" in location_res.text

        pdf_res = client.get(f"/papers/{paper_id}/pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"

        # 4. POST /ask/stream
        stream_res = client.post(
            "/ask/stream",
            json={"question": "开发集的 NOINFO 数量是多少？", "paper_ids": [paper_id]},
        )
        assert stream_res.status_code == 200
        assert stream_res.headers["content-type"].startswith("text/event-stream")
        assert stream_res.headers["cache-control"] == "no-cache"
        assert stream_res.headers["x-accel-buffering"] == "no"
        events = _parse_sse(stream_res.text)
        stages = [data["stage"] for name, data in events if name == "stage"]
        assert stages == ["翻译查询", "检索 1 篇论文", "生成回答", "核对原文引文与数值"]
        [(_, stream_result)] = [(name, data) for name, data in events if name == "result"]
        assert stream_result["answerable"] is True
        assert stream_result["answer"] == "开发集的 NOINFO 数量为 112。"

        # 5. DELETE /papers/{paper_id}
        assert client.delete(f"/papers/{paper_id}").status_code == 204
        assert client.get(f"/papers/{paper_id}").status_code == 404
        assert client.delete(f"/papers/{paper_id}").status_code == 404
