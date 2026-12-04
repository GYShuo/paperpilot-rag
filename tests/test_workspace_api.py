"""Exercise the workspace endpoints without downloading models or using API quota."""

import json
import re
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import httpx2
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import RateLimitError

from paper_rag.api import main
from paper_rag.generation.config import LLMConfig
from paper_rag.retrieval import embedder as embedder_module


class FakeTokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, add_special_tokens=True, **kwargs):
        matches = list(re.finditer(r"\S+", text))
        ids = list(range(1, len(matches) + 1))
        return {
            "input_ids": [101, *ids, 102] if add_special_tokens else ids,
            "offset_mapping": [match.span() for match in matches],
        }


class FakeEmbedder:
    dimension = 2
    max_seq_length = 256
    model_name = "workspace-test"
    model = SimpleNamespace(tokenizer=FakeTokenizer())

    def __init__(self, device):
        pass

    def count(self, text):
        return len(text.split()) + 2

    def encode_windows(self, windows, **kwargs):
        return np.tile(self.encode_query(""), (len(windows), 1))

    def encode_query(self, question):
        return np.array([1.0, 0.0], dtype=np.float32)


def pdf_bytes(title, page_number):
    with pymupdf.open() as doc:
        doc.set_metadata({"title": title})
        for _ in range(page_number):
            page = doc.new_page()
        page.insert_text((72, 72), f"{title} reports 28 participants.")
        return doc.tobytes()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "TextEmbedder", FakeEmbedder)
    monkeypatch.setattr(embedder_module, "TextEmbedder", FakeEmbedder)
    monkeypatch.setattr(
        main,
        "GPTOSSTokenCounter",
        lambda model: SimpleNamespace(count=lambda text: len(text.split())),
    )
    config = LLMConfig(
        _env_file=None,
        api_key="fake-test-key",
        base_url="https://provider.example/v1",
        model="gpt-oss-120b",
    )
    monkeypatch.setattr(main, "LLMConfig", lambda: config)
    sdk = Mock()
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", lambda **kwargs: sdk)
    app = main.create_app(
        db_path=tmp_path / "library.sqlite3",
        index_root=tmp_path / "indexes",
        upload_root=tmp_path / "uploads",
    )
    with TestClient(app) as client:
        yield client, sdk


def upload(client, title, page):
    pdf = pdf_bytes(title, page)
    files = {"file": ("paper.pdf", pdf, "application/pdf")}
    response = client.post("/papers", files=files)
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["paper"]["status"] == "ready"
    assert result["paper"]["title"] == title
    assert result["reused_index"] is False
    return result["paper"]["paper_id"]


def completion(answer, *, answerable=True, citations=("E1",)):
    data = {"answer": answer, "answerable": answerable, "citations": list(citations)}
    return SimpleNamespace(
        model="gpt-oss-120b",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps(data)),
            )
        ],
        usage=None,
    )


def verify_citations(client, result, pages):
    assert result["answerable"] is True
    assert {
        item["paper_id"]: item["page_number"] for item in result["citations"]
    } == pages
    for item in result["citations"]:
        link = urlsplit(item["source_url"])
        assert link.path == f"/papers/{item['paper_id']}/pdf"
        assert link.fragment == f"page={pages[item['paper_id']]}"
        pdf = client.get(link.path, headers={"Range": "bytes=0-4"})
        assert pdf.status_code == 206
        assert pdf.headers["Content-Type"] == "application/pdf"
        assert pdf.content == b"%PDF-"


def test_single_comparison_and_unanswerable(workspace):
    client, sdk = workspace
    first = upload(client, "First Study", 2)
    second = upload(client, "Second Study", 3)
    generator = sdk.chat.completions.create
    generator.side_effect = [
        completion("There were 28 participants [E1]."),
        completion(
            "Both studies had 28 participants [E1] [E2].", citations=("E1", "E2")
        ),
        completion("unanswerable", answerable=False, citations=()),
    ]

    question = "How many participants were reported?"
    single = client.post("/ask", json={"question": question, "paper_ids": [first]})
    assert single.status_code == 200, single.text
    verify_citations(client, single.json(), {first: 2})

    compared = client.post(
        "/ask", json={"question": question, "paper_ids": [first, second]}
    )
    assert compared.status_code == 200, compared.text
    verify_citations(client, compared.json(), {first: 2, second: 3})

    unanswerable = client.post(
        "/ask", json={"question": "What was their phone number?", "paper_ids": [first]}
    )
    assert unanswerable.status_code == 200, unanswerable.text
    assert unanswerable.json() == {
        "answerable": False,
        "answer": "unanswerable",
        "citations": [],
    }


@pytest.mark.parametrize(
    ("upstream_retry_after", "expected_retry_after"),
    [
        ("35", "35"),
        ("Fri, 04 Dec 2026 07:00:00 GMT", "Fri, 04 Dec 2026 07:00:00 GMT"),
        ("invalid", None),
        ("Fri, 31 Dec 9999 23:59:59 -0100", None),
        (None, None),
    ],
)
def test_provider_rate_limit_reaches_workspace(
    workspace, upstream_retry_after, expected_retry_after
):
    client, sdk = workspace
    paper_id = upload(client, "First Study", 2)
    request = httpx2.Request("POST", "https://provider.example/v1/chat/completions")
    headers = {"Retry-After": upstream_retry_after} if upstream_retry_after else {}
    response = httpx2.Response(429, request=request, headers=headers)
    sdk.chat.completions.create.side_effect = RateLimitError(
        "Private provider details", response=response, body=None
    )

    result = client.post(
        "/ask", json={"question": "How many?", "paper_ids": [paper_id]}
    )

    assert result.status_code == 429, result.text
    assert "request limit" in result.json()["detail"]
    assert "Private provider details" not in result.text
    assert result.headers.get("Retry-After") == expected_retry_after
    sdk.close.assert_called_once()


def test_bad_provider_json_returns_a_controlled_error(workspace):
    client, sdk = workspace
    paper_id = upload(client, "First Study", 2)
    bad_completion = completion("unused")
    bad_completion.choices[0].message.content = "not JSON"
    sdk.chat.completions.create.return_value = bad_completion

    result = client.post(
        "/ask", json={"question": "How many?", "paper_ids": [paper_id]}
    )

    assert result.status_code == 502, result.text
    assert result.json() == {"detail": "LLM request or response failed."}
    assert "Retry-After" not in result.headers
    sdk.close.assert_called_once()
