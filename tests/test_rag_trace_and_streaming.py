import json
import re
import sys
from importlib.metadata import version
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

import paper_rag
from paper_rag.api import main as api
from paper_rag.api.main import create_app
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.llm_client import (
    LLMClient,
    LLMGenerationError,
    LLMStreamCancelled,
    _IncrementalJsonAnswerExtractor,
)
from paper_rag.retrieval.config import RetrievalConfig
from paper_rag.retrieval.reranker import RerankedRetrievalResult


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


def _make_pdf(title: str, paragraphs: list[str]) -> bytes:
    with pymupdf.open() as document:
        document.set_metadata({"title": title})
        for text in paragraphs:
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


def _make_stream_chunk(
    content: str | None = None,
    *,
    finish_reason: str | None = None,
    usage=None,
    model: str | None = "fixture-stream-model",
):
    return SimpleNamespace(
        model=model,
        usage=usage,
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                delta=SimpleNamespace(content=content),
            )
        ],
    )


class _ClosableStream:
    def __init__(self, chunks, *, on_yield=None) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self._on_yield = on_yield
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._index >= len(self._chunks):
            raise StopIteration
        item = self._chunks[self._index]
        self._index += 1
        if self._on_yield is not None:
            self._on_yield(self._index, item)
        return item

    def close(self) -> None:
        self.closed = True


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


# ---------------------------------------------------------------------------
# 1. P0 Healthz & CLI --open & Version 0.99
# ---------------------------------------------------------------------------


def test_healthz_endpoint_zero_upstream_calls(tmp_path):
    app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
    )
    with TestClient(app) as client:
        res = client.get("/healthz")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    assert res.json() == {"status": "ok", "version": version("paper-rag")}
    assert res.json()["version"] == "0.99"


def test_cli_open_flag_schedules_browser_launch(monkeypatch):
    opened: list[str] = []
    uvicorn_calls: list[tuple[str, str, int]] = []
    timers: list[object] = []

    class _ImmediateTimer:
        def __init__(self, interval, fn, args=()):
            self.interval = interval
            self.fn = fn
            self.args = args
            self.daemon = False

        def start(self):
            timers.append(self)
            self.fn(*self.args)

    monkeypatch.setattr(paper_rag, "Timer", _ImmediateTimer)
    monkeypatch.setattr(paper_rag.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(
        paper_rag.uvicorn,
        "run",
        lambda app_path, host, port: uvicorn_calls.append((app_path, host, port)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["paper-rag", "--host", "0.0.0.0", "--port", "8011", "--open"],
    )

    paper_rag.main()

    assert len(timers) == 1
    assert timers[0].daemon is True
    assert opened == ["http://127.0.0.1:8011/workspace"]
    assert uvicorn_calls == [("paper_rag.api.web:app", "0.0.0.0", 8011)]


# ---------------------------------------------------------------------------
# 2. P1-B Incremental JSON Extractor & LLMClient Streaming
# ---------------------------------------------------------------------------


def test_incremental_json_answer_extractor_claims_escapes_and_filtering():
    payload = (
        '{"answerable": true, "claims": ['
        '{"text": "First \\"claim\\" with \\u4e2d\\u6587\\nline.", '
        '"citations": [{"evidence_id": "E1", "quote": "DO NOT EMIT QUOTE"}]}, '
        '{"text": "Second claim\\\\path.", "citations": [{"evidence_id": "E2", "quote": "IGNORE"}]}'
        "]}"
    )

    extractor = _IncrementalJsonAnswerExtractor()
    pieces = [extractor.feed(payload[i : i + 2]) for i in range(0, len(payload), 2)]
    combined = "".join(pieces)

    assert combined == 'First "claim" with 中文\nline.\nSecond claim\\path.'
    assert "DO NOT EMIT" not in combined
    assert "IGNORE" not in combined
    assert "E1" not in combined


def test_incremental_json_answer_extractor_top_level_answer_field():
    payload = '{"answer": "Standalone \\u7b54\\u6848 text.", "citations": ["E1"]}'
    extractor = _IncrementalJsonAnswerExtractor()
    emitted = "".join(extractor.feed(ch) for ch in payload)
    assert emitted == "Standalone 答案 text."


def test_llm_client_streaming_on_delta_usage_and_mlx_mode():
    raw_json = (
        '{"claims":[{"text":"共招募 28 名参与者。",'
        '"citations":[{"evidence_id":"E1","quote":"28 participants"}]}]}'
    )
    stream = _ClosableStream(
        [
            _make_stream_chunk(raw_json[:15]),
            _make_stream_chunk(raw_json[15:35]),
            _make_stream_chunk(raw_json[35:], finish_reason="stop"),
            SimpleNamespace(
                model="fixture-stream-model",
                choices=[],
                usage=SimpleNamespace(prompt_tokens=40, completion_tokens=15, total_tokens=55),
            ),
        ]
    )
    mock_openai = Mock()
    mock_openai.chat.completions.create.return_value = stream

    openai_cfg = LLMConfig(
        _env_file=None,
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="gpt-test",
        api_mode="openai",
    )
    deltas: list[str] = []
    res = LLMClient(openai_cfg, client=mock_openai).generate_json(
        [{"role": "user", "content": "hi"}],
        on_delta=deltas.append,
    )

    assert "".join(deltas) == "共招募 28 名参与者。"
    assert stream.closed is True
    assert res.total_tokens == 55
    assert res.data["claims"][0]["text"] == "共招募 28 名参与者。"
    call_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert call_kwargs["stream"] is True
    assert call_kwargs["stream_options"] == {"include_usage": True}

    # MLX mode must omit stream_options
    mlx_stream = _ClosableStream([_make_stream_chunk('{"answer": "ok"}', finish_reason="stop")])
    mock_mlx = Mock()
    mock_mlx.chat.completions.create.return_value = mlx_stream
    mlx_cfg = openai_cfg.model_copy(update={"api_mode": "mlx"})
    mlx_deltas: list[str] = []
    mlx_res = LLMClient(mlx_cfg, client=mock_mlx).generate_json(
        [{"role": "user", "content": "hi"}],
        on_delta=mlx_deltas.append,
    )
    assert mlx_res.data == {"answer": "ok"}
    assert mlx_deltas == ["ok"]
    assert "stream_options" not in mock_mlx.chat.completions.create.call_args.kwargs


def test_llm_client_streaming_cancel_closes_stream_and_raises():
    cancel_event = Event()

    def _on_yield(index, _item):
        if index == 2:
            cancel_event.set()

    stream = _ClosableStream(
        [
            _make_stream_chunk('{"claims":[{"text":"Partial '),
            _make_stream_chunk('still streaming"}]}', finish_reason="stop"),
        ],
        on_yield=_on_yield,
    )
    mock_openai = Mock()
    mock_openai.chat.completions.create.return_value = stream
    cfg = LLMConfig(
        _env_file=None,
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="gpt-test",
    )
    deltas: list[str] = []

    with pytest.raises(LLMStreamCancelled):
        LLMClient(cfg, client=mock_openai).generate_json(
            [{"role": "user", "content": "hi"}],
            on_delta=deltas.append,
            cancel_event=cancel_event,
        )

    assert deltas == ["Partial "]
    assert stream.closed is True


def test_llm_client_streaming_truncated_length_raises():
    stream = _ClosableStream(
        [_make_stream_chunk('{"answer": "cut off', finish_reason="length")]
    )
    mock_openai = Mock()
    mock_openai.chat.completions.create.return_value = stream
    cfg = LLMConfig(
        _env_file=None,
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="gpt-test",
    )
    with pytest.raises(LLMGenerationError) as err:
        LLMClient(cfg, client=mock_openai).generate_json(
            [{"role": "user", "content": "hi"}],
            on_delta=lambda _d: None,
        )
    assert err.value.code == "model_response_truncated"


# ---------------------------------------------------------------------------
# 3. End-to-End /ask/stream (deltas + trace + reranker + history)
# ---------------------------------------------------------------------------


def test_ask_stream_emits_deltas_and_persists_trace_with_reranker(
    tmp_path, monkeypatch
):
    embedder = _make_embedder()
    monkeypatch.setattr(api, "TextEmbedder", lambda **kwargs: embedder)
    monkeypatch.setattr("paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: embedder)

    config = LLMConfig(
        _env_file=None,
        api_key="fixture",
        base_url="https://api.example.com/v1",
        model="gpt-oss-120b",
        api_mode="openai",
    )
    monkeypatch.setattr(api, "LLMConfig", lambda: config)
    monkeypatch.setattr(
        api,
        "PromptTokenCounter",
        lambda model: SimpleNamespace(count=lambda text: len(text.split())),
    )

    class _FakeReranker:
        model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        def rerank(self, query, candidates, *, top_n=25):
            # Reverse order of candidates so rank shifts appear clearly in trace
            reversed_hits = list(reversed(candidates[:top_n]))
            reranked = [
                RerankedRetrievalResult(
                    rank=rank,
                    score=10.0 - rank,
                    chunk=hit.chunk,
                    initial_rank=hit.rank,
                    initial_score=hit.score,
                    rerank_score=10.0 - rank,
                    dense_rank=getattr(hit, "dense_rank", None),
                    bm25_rank=getattr(hit, "bm25_rank", None),
                )
                for rank, hit in enumerate(reversed_hits, start=1)
            ]
            return tuple(reranked)

    def _complete(**kwargs):
        system = kwargs["messages"][0]["content"]
        if system.startswith(("Turn the question", "Rewrite the input question")):
            return SimpleNamespace(
                model="gpt-oss-120b",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"query": "study participant count"}'),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        assert kwargs["stream"] is True
        prompt = kwargs["messages"][1]["content"]
        match = re.search(
            r"(?m)^\[(E\d+)\][^\n]+\n[^\n]*28 participants",
            prompt,
        )
        assert match is not None, f"Missing target passage in prompt: {prompt}"
        eid = match.group(1)
        json_text = (
            f'{{"claims":[{{"text":"共招募 28 名参与者。",'
            f'"citations":[{{"evidence_id":"{eid}","quote":"28 participants"}}]}}]}}'
        )
        return _ClosableStream(
            [
                _make_stream_chunk(json_text[:18]),
                _make_stream_chunk(json_text[18:45]),
                _make_stream_chunk(json_text[45:], finish_reason="stop"),
                SimpleNamespace(
                    model="gpt-oss-120b",
                    choices=[],
                    usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
                ),
            ]
        )

    provider = Mock()
    provider.models.list.return_value = SimpleNamespace(data=[])
    provider.chat.completions.create.side_effect = _complete
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", lambda **kw: provider)

    # Enable reranker in isolated RetrievalConfig
    rerank_cfg = RetrievalConfig(
        _env_file=None,
        reranker_enabled=True,
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        reranker_top_n=25,
    )
    monkeypatch.setattr("paper_rag.retrieval.config.RetrievalConfig", lambda: rerank_cfg)
    monkeypatch.setattr(api, "RetrievalConfig", lambda: rerank_cfg)
    monkeypatch.setattr(
        api,
        "CrossEncoderReranker",
        lambda **kwargs: _FakeReranker(),
        raising=False,
    )
    monkeypatch.setattr(
        "paper_rag.api.dependencies.CrossEncoderReranker",
        lambda **kwargs: _FakeReranker(),
    )

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
    )

    pdf = _make_pdf(
        "Trace Study",
        [
            "The introduction discusses virtual reality locomotion.",
            "A total of 28 participants attended the user study.",
        ],
    )
    with TestClient(test_app) as client:
        paper_id = (
            client.post("/papers", files={"file": ("trace.pdf", pdf)})
            .raise_for_status()
            .json()["paper"]["paper_id"]
        )

        res = client.post(
            "/ask/stream",
            json={
                "question": "这项研究有多少名参与者？",
                "paper_ids": [paper_id],
                "save_to_history": True,
            },
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

        stages = [data["stage"] for name, data in events if name == "stage"]
        assert stages == ["翻译查询", "检索 1 篇论文", "生成回答", "核对原文引文与数值"]

        deltas = [data for name, data in events if name == "delta"]
        assert len(deltas) >= 1
        assert "".join(item["text"] for item in deltas) == "共招募 28 名参与者。"

        [(_, result)] = [(name, data) for name, data in events if name == "result"]
        trace = result["trace"]
        assert trace is not None
        assert trace["mode"] == "single"
        assert trace["translated_query"] == "study participant count"
        assert trace["reranker_enabled"] is True
        assert trace["reranker_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert trace["reranker_top_n"] == 25
        assert trace["tokens"]["total_tokens"] == 150
        assert trace["tokens"]["context_budget"] > 0
        assert trace["timings"]["total_ms"] >= 0
        assert len(trace["candidates"]) == 2
        assert any(c["cited"] and c["evidence_id"] in {"E1", "E2"} for c in trace["candidates"])
        assert any(c["initial_rank"] is not None for c in trace["candidates"])

        # Persisted reading history retains trace
        history = client.get("/reading-history").raise_for_status().json()["entries"]
        assert len(history) == 1
        assert history[0]["result"]["trace"]["translated_query"] == "study participant count"
