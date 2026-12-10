import json
import re
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import AnyHttpUrl

from paper_rag.api import main as api
from paper_rag.api.main import QA_ERROR_HEADER, create_app
from paper_rag.api.pdf_location import render_pdf_location
from paper_rag.api.web import app as workspace_app
from paper_rag.data.library_snapshot import backup_library, restore_library
from paper_rag.data.paper_library import PaperLibrary
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.retrieval.config import RetrievalConfig
from paper_rag.schemas import PageRegion

ENGLISH_QUERY = "How many participants were in each study?"
CHINESE_QUESTION = "每篇研究各有多少名參與者？"
FIRST_EVIDENCE = "The study enrolled 28 participants."
SECOND_EVIDENCE = "The study enrolled 16 participants."


class FixtureTokenizer:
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
def workspace(tmp_path, monkeypatch):
    embedder = Mock(
        model=SimpleNamespace(tokenizer=FixtureTokenizer()),
        model_name="fixture-embedder",
        max_seq_length=128,
        dimension=2,
    )
    embedder.count.side_effect = lambda text: len(text.split()) + 2
    embedder.encode_windows.side_effect = lambda windows, **kwargs: np.tile(
        [1.0, 0.0], (len(windows), 1)
    )
    embedder.encode_query.return_value = np.array([1.0, 0.0], dtype=np.float32)
    monkeypatch.setattr("paper_rag.api.main.TextEmbedder", lambda **kwargs: embedder)
    monkeypatch.setattr(
        "paper_rag.retrieval.embedder.TextEmbedder", lambda **kwargs: embedder
    )

    config = LLMConfig(
        api_key="fixture",
        base_url="https://example.invalid/v1",
        model="openai/gpt-oss-120b",
        _env_file=None,
    )
    provider = Mock()
    monkeypatch.setattr("paper_rag.api.main.LLMConfig", lambda: config)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", lambda **kw: provider)
    monkeypatch.setattr(
        "paper_rag.api.main.PromptTokenCounter",
        lambda model: SimpleNamespace(count=lambda text: len(text.split())),
    )

    app = create_app(tmp_path / "library.db", tmp_path / "indexes", tmp_path / "pdfs")
    with TestClient(app) as client:
        yield client, embedder.encode_query, provider.chat.completions.create


def upload_pdf(client, name, evidence, *, first_page_text=None, extra_pages=()):
    with pymupdf.open() as document:
        document.set_metadata({"title": name})
        first_page = document.new_page()
        if first_page_text is not None:
            first_page.insert_text((72, 72), first_page_text)
        document.new_page().insert_text((72, 72), evidence)
        for text in extra_pages:
            document.new_page().insert_text((72, 72), text)
        pdf = document.tobytes()

    response = client.post("/papers", files={"file": (f"{name}.pdf", pdf)})
    assert response.status_code == 201
    return response.json()["paper"]["paper_id"], pdf


def test_pdf_reading_page_checks_physical_pages_and_updates_only_one_paper(workspace):
    client, _, provider = workspace
    first, _ = upload_pdf(client, "Reading position", FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Another paper", SECOND_EVIDENCE)
    paper = f"/papers/{first}"
    position = f"{paper}/reading-position"
    assert client.get(f"{paper}/notebook").json().get("reading_page") is None

    assert client.put(position, json={"page_number": 2}).raise_for_status().json() == {
        "page_number": 2
    }
    pages = {
        record["paper_id"]: record.get("reading_page")
        for record in client.get("/papers").json()
    }
    assert pages == {first: 2, second: None}
    assert client.get(f"{paper}/notebook").json()["reading_page"] == 2

    for bad_page in (0, 3, 1.5, True, "1"):
        assert client.put(position, json={"page_number": bad_page}).status_code == 422
    assert client.get(paper).json()["reading_page"] == 2
    assert (
        client.put(
            "/papers/unknown/reading-position", json={"page_number": 1}
        ).status_code
        == 404
    )

    assert (
        client.put(position, json={"page_number": 1})
        .raise_for_status()
        .json()["page_number"]
        == 1
    )
    client.put(position, json={"page_number": None}).raise_for_status()
    client.put(position, json={"page_number": None}).raise_for_status()
    assert "reading_page" not in client.get(paper).json()
    provider.assert_not_called()


def test_pdf_reading_page_survives_archive_and_restored_library(workspace, tmp_path):
    client, _, _ = workspace
    paper_id, _ = upload_pdf(client, "Read after restore", FIRST_EVIDENCE)
    paper = f"/papers/{paper_id}"
    client.put(f"{paper}/reading-position", json={"page_number": 2}).raise_for_status()
    assert (
        client.post(f"{paper}/archive").raise_for_status().json()["reading_page"] == 2
    )
    snapshot = tmp_path / "reading-backup"
    restored = tmp_path / "reading-restored"
    backup_library(tmp_path / "library.db", snapshot)
    restore_library(snapshot, restored)

    with TestClient(
        create_app(restored / "paper_library.sqlite3", process_imports=False)
    ) as recovered:
        record = recovered.get(paper).raise_for_status().json()
        assert record["status"] == "archived"
        assert record["reading_page"] == 2
        assert recovered.get(f"{paper}/notebook").json()["reading_page"] == 2
        assert recovered.get(f"{paper}/pdf").status_code == 200
        assert recovered.post(f"{paper}/restore").json()["reading_page"] == 2


def model_response(**payload):
    message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
        model="fixture-model",
    )


@pytest.mark.parametrize("scope_supported", [True, False])
def test_study_scope_separates_retrieval_and_merges_pdf_references(
    workspace, scope_supported
):
    client, _, complete = workspace
    measured = "The user study observed fewer resets with the portal system."
    limitation = "The experiment excluded physical obstacles."
    paper, _ = upload_pdf(client, "Portal study", measured, extra_pages=[limitation])
    observed_prompts = []

    def respond(**kwargs):
        system, user = (message["content"] for message in kwargs["messages"])
        if system.startswith("Rewrite the input question"):
            return model_response(query="experiment excluded physical obstacles")
        observed_prompts.append(user.split("Retrieved evidence:", 1)[0])
        is_scope = len(observed_prompts) == 2
        if is_scope and not scope_supported:
            return model_response(claims=[])
        quote = limitation if is_scope else measured
        match = re.search(r"(?m)^\[(E\d+)\][^\n]+\n" + re.escape(quote), user)
        assert match is not None
        return model_response(
            claims=[
                {
                    "text": "原实验没有实体障碍物。" if is_scope else "实测重置较少。",
                    "citations": [{"evidence_id": match[1], "quote": quote}],
                }
            ]
        )

    complete.side_effect = respond
    question = (
        "如果用于有实体障碍物的场地，用户实验能支持什么？请说明实测结果和场地局限。"
    )
    response = client.post(
        "/ask",
        json={"question": question, "paper_ids": [paper], "save_to_history": True},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(observed_prompts) == 2
    assert "有实体障碍物" not in observed_prompts[0]
    assert "有实体障碍物" in observed_prompts[1]
    assert result["answerable"] is scope_supported
    if scope_supported:
        assert [c["page_number"] for c in result["citations"]] == [2, 3]
        assert [c["evidence_id"] for c in result["citations"]] == ["E1", "E2"]
        assert result["claims"][0]["text"].startswith("实测结果")
        assert result["claims"][1]["text"].startswith("局限与后续验证")
        assert [c["citations"][0]["evidence_id"] for c in result["claims"]] == [
            "E1",
            "E2",
        ]
    else:
        assert result["citations"] == []
    history = client.get("/reading-history").json()["entries"]
    assert [entry["question"] for entry in history] == [question]
    assert history[0]["result"]["claims"] == result["claims"]


@pytest.mark.parametrize("wrong_number", [False, True])
def test_local_comparison_rechecks_independent_values_when_combined_claim_is_ambiguous(
    workspace, monkeypatch, wrong_number
):
    client, _, complete = workspace
    config = api.LLMConfig().model_copy(update={"api_mode": "mlx"})
    monkeypatch.setattr(api, "LLMConfig", lambda: config)
    first, _ = upload_pdf(client, "First paper", FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Second paper", SECOND_EVIDENCE)

    def respond(**kwargs):
        system, prompt = (message["content"] for message in kwargs["messages"])
        if system.startswith(("Turn the question", "Rewrite the input question")):
            return model_response(query="study participant count")
        evidence = [
            (quote, match[1])
            for quote in (FIRST_EVIDENCE, SECOND_EVIDENCE)
            if (
                match := re.search(
                    r"(?m)^\[(E\d+)\][^\n]+\n" + re.escape(quote), prompt
                )
            )
        ]
        if len(evidence) == 2:
            return model_response(
                claims=[
                    {
                        "text": "两篇各有28人和37人。"
                        if wrong_number
                        else "两篇各有28人和16人。",
                        "citations": [
                            {"evidence_id": item, "quote": quote}
                            for quote, item in evidence
                        ],
                    }
                ]
            )
        ((quote, evidence_id),) = evidence
        return model_response(
            claims=[
                {
                    "text": "共有28人。" if quote == FIRST_EVIDENCE else "共有16人。",
                    "citations": [{"evidence_id": evidence_id, "quote": quote}],
                }
            ]
        )

    complete.side_effect = respond
    response = client.post(
        "/ask",
        json={"question": "两篇论文各有多少名参与者？", "paper_ids": [first, second]},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert [citation["paper_id"] for citation in result["citations"]] == [first, second]
    claims = result["claims"]
    assert [claim["citations"][0]["evidence_id"] for claim in claims] == ["E1", "E2"]
    assert "28" in claims[0]["text"] and "16" in claims[1]["text"]


def test_table_citation_returns_the_indexed_row_and_pdf_page(
    workspace, tmp_path, monkeypatch
):
    client, _, complete = workspace
    with pymupdf.open() as document:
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
        pdf = document.tobytes()

    uploaded = client.post("/papers", files={"file": ("rows.pdf", pdf)})
    assert uploaded.status_code == 201, uploaded.text
    paper_id = uploaded.json()["paper"]["paper_id"]
    row = "Table 2: Claim labels.\nFold: Dev | NOINFO: 112"

    def answer(**kwargs):
        prompt = kwargs["messages"][1]["content"]
        match = re.search(r"(?m)^\[(E\d+)\][^\n]+\n" + re.escape(row), prompt)
        assert match is not None
        return model_response(
            claims=[
                {
                    "text": "The development set has 112 NOINFO claims.",
                    "citations": [{"evidence_id": match[1], "quote": "112"}],
                }
            ]
        )

    complete.side_effect = answer
    question = {
        "question": "What is the development set's NOINFO count?",
        "paper_ids": [paper_id],
        "save_to_history": True,
    }
    response = client.post("/ask", json=question)
    assert response.status_code == 200, response.text
    result = response.json()
    (citation,) = result["citations"]
    assert citation["kind"] == "table"
    assert citation["text"] == row
    assert citation["source_url"] == f"http://testserver/papers/{paper_id}/pdf#page=2"
    assert result["claims"][0]["citations"][0]["quote"] == row
    location = citation.get("location_url")
    assert location
    preview = client.get(location)
    assert preview.status_code == 200, preview.text
    assert 'id="row-marker"' in preview.text
    assert "data:image/png;base64," in preview.text
    assert f"/papers/{paper_id}/pdf#page=2" in preview.text
    url = httpx.URL(location)
    assert client.get(str(url.copy_merge_params({"page": 3}))).status_code == 404
    assert (
        client.get(str(url.copy_merge_params({"box": "nan,0,1,1"}))).status_code == 422
    )
    left, top, right, bottom = map(float, url.params["box"].split(","))
    skew = (bottom - top) * 0.15
    quad = (left, top + skew, right, top, right, bottom - skew, left, bottom)
    tilted = client.get(str(url.copy_merge_params({"quad": ",".join(map(str, quad))})))
    assert tilted.status_code == 200
    assert (
        "clip-path: polygon(0.0000% 15.0000%, 100.0000% 0.0000%, 100.0000% 85.0000%, 0.0000% 100.0000%);"
        in tilted.text
    )
    crossed = (*quad[:2], *quad[4:6], *quad[2:4], *quad[6:])
    invalid = client.get(
        str(url.copy_merge_params({"quad": ",".join(map(str, crossed))}))
    )
    assert invalid.status_code == 422

    notebook = f"/papers/{paper_id}/notebook"
    assert (
        client.put(
            notebook, json={"text": "复查开发集的标注。", "version": 0}
        ).status_code
        == 200
    )
    endpoint = f"/reading-history/{result['history_id']}/bookmarks"
    assert client.post(f"{endpoint}/E999").status_code == 404
    saved = (
        client.post(f"{endpoint}/{citation['evidence_id']}").raise_for_status().json()
    )
    assert saved["citation"]["location_url"] == location
    assert saved["question"] == question["question"]
    assert client.post(f"{endpoint}/{citation['evidence_id']}").json() == saved
    another = client.post("/ask", json=question).raise_for_status().json()
    duplicate = (
        client.post(
            f"/reading-history/{another['history_id']}/bookmarks/{another['citations'][0]['evidence_id']}"
        )
        .raise_for_status()
        .json()
    )
    assert duplicate["id"] == saved["id"]
    assert client.get(notebook).json()["bookmarks"] == [saved]

    topic = (
        client.post("/topics", json={"title": "论文筛选证据"}).raise_for_status().json()
    )
    topic_path = f"/topics/{topic['id']}"
    evidence_path = f"{topic_path}/evidence/{saved['id']}"
    assert client.post(evidence_path).status_code == 409
    client.put(
        f"{topic_path}/papers", json={"paper_ids": [paper_id]}
    ).raise_for_status()
    before_attach = (
        client.get(f"{topic_path}/search", params={"q": "NOINFO 112"})
        .raise_for_status()
        .json()
    )
    assert [item["kind"] for item in before_attach["results"]] == ["bookmark"]
    evidence = client.post(evidence_path).raise_for_status().json()
    assert evidence["number"] == 1
    assert evidence["citation"] == saved["citation"]
    assert client.post(evidence_path).raise_for_status().json() == evidence
    summary = "开发集有 112 项〔证据 1〕。"
    updated = {"title": "论文筛选证据", "text": summary, "version": 0}
    client.put(topic_path, json=updated).raise_for_status()
    client.post(f"/papers/{paper_id}/archive").raise_for_status()
    backup = tmp_path / "notebook-backup"
    restored = tmp_path / "notebook-restored"
    backup_library(tmp_path / "library.db", backup)
    restore_library(backup, restored)
    monkeypatch.setenv("PAPERPILOT_DATA_DIR", str(restored))
    with TestClient(create_app(process_imports=False)) as recovered:
        loaded = recovered.get(notebook).raise_for_status().json()
        assert loaded["note"]["text"] == "复查开发集的标注。"
        [bookmark] = loaded["bookmarks"]
        assert bookmark["citation"]["source_url"] == f"/papers/{paper_id}/pdf#page=2"
        assert (
            'id="row-marker"'
            in recovered.get(bookmark["citation"]["location_url"]).text
        )
        exported = recovered.get(f"{notebook}.md").raise_for_status()
        assert exported.headers["content-type"].startswith("text/markdown")
        assert exported.headers["content-disposition"].startswith("attachment;")
        assert exported.headers["cache-control"] == "no-store"
        assert "复查开发集的标注。" in exported.text
        assert question["question"] in exported.text
        assert "> Fold: Dev | NOINFO: 112" in exported.text
        assert f"http://testserver{location}" in exported.text
        assert str(tmp_path) not in exported.text
        topic_export = recovered.get(f"{topic_path}.md").raise_for_status()
        assert "# 论文筛选证据" in topic_export.text
        assert "复查开发集的标注。" in topic_export.text
        assert question["question"] in topic_export.text
        inline = f"[证据 1](<http://testserver{location}>)"
        assert f"开发集有 112 项{inline}。" in topic_export.text
        assert "### 小结证据" in topic_export.text
        assert recovered.get(topic_path).json()["evidence"] == [evidence]
        search = f"{topic_path}/search"
        [hit] = (
            recovered.get(search, params={"q": "ＮＯＩＮＦＯ 112"})
            .raise_for_status()
            .json()["results"]
        )
        assert hit["kind"] == "summary_evidence" and hit["number"] == 1
        assert "NOINFO: 112" in hit["snippet"]
        assert hit["location_url"] == location
        delete = f"/papers/{paper_id}/bookmarks/{saved['id']}"
        assert recovered.delete(delete).status_code == 204
        assert recovered.get(notebook).json()["bookmarks"] == []
        resaved = (
            recovered.post(f"{endpoint}/{citation['evidence_id']}")
            .raise_for_status()
            .json()
        )
        assert resaved["id"] != saved["id"]
        assert (
            recovered.post(f"{topic_path}/evidence/{resaved['id']}").json() == evidence
        )
        assert recovered.delete(f"{topic_path}/papers/{paper_id}").status_code == 204
        assert (
            recovered.post(f"{topic_path}/evidence/{resaved['id']}").status_code == 409
        )
        detached = recovered.get(f"{topic_path}.md").raise_for_status().text
        assert f"开发集有 112 项{inline}。" in detached
        assert "> Fold: Dev | NOINFO: 112" in detached
        assert "复查开发集的标注。" not in detached
        [historic] = (
            recovered.get(search, params={"q": "development set"})
            .raise_for_status()
            .json()["results"]
        )
        assert historic["kind"] == "summary_evidence" and historic["matched_question"]
        recovered.put(
            topic_path, json={**updated, "text": "待复核〔证据 99〕", "version": 1}
        ).raise_for_status()
        without_reference = recovered.get(f"{topic_path}.md").raise_for_status().text
        assert "待复核〔证据 99〕" in without_reference
        assert "### 小结证据" not in without_reference
        assert location not in without_reference
        assert recovered.get(search, params={"q": "NOINFO 112"}).json()["results"] == []
        recovered_history = recovered.get("/reading-history").raise_for_status().json()
        assert len(recovered_history["entries"]) == 2


def test_notebook_rejects_a_stale_save_and_keeps_papers_separate(workspace):
    client, _, complete = workspace
    first, _ = upload_pdf(client, "Study A", FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Study B", SECOND_EVIDENCE)
    notes = f"/papers/{first}/notebook"
    assert client.get(notes).raise_for_status().json() == {
        "note": {"text": "", "version": 0, "updated_at": None},
        "bookmarks": [],
        "next_before": None,
    }
    written = client.put(notes, json={"text": "研究方法\n核对样本量", "version": 0})
    assert written.raise_for_status().json()["version"] == 1
    stale = client.put(notes, json={"text": "另一窗口的旧草稿", "version": 0})
    assert stale.status_code == 409
    assert client.get(notes).json()["note"]["text"] == "研究方法\n核对样本量"
    again = client.put(notes, json={"text": "研究方法\n已核对样本量", "version": 1})
    assert again.raise_for_status().json()["version"] == 2
    assert client.get(f"/papers/{second}/notebook").json()["note"]["text"] == ""
    assert (
        client.put(
            "/papers/unknown/notebook", json={"text": "未知", "version": 0}
        ).status_code
        == 404
    )
    complete.assert_not_called()


def test_empty_library_topic_can_be_deleted(workspace):
    client, _, complete = workspace
    topic = client.post("/topics", json={"title": "待读专题"}).raise_for_status().json()
    path = f"/topics/{topic['id']}"
    assert client.get(
        f"{path}/search", params={"q": "试用"}
    ).raise_for_status().json() == {
        "results": [],
        "next_offset": None,
    }
    assert client.delete(f"/topics/{topic['id']}").status_code == 204
    assert client.get(f"{path}/search", params={"q": "试用"}).status_code == 404
    complete.assert_not_called()


def test_topics_organize_live_paper_notes_and_keep_edits_independent(workspace):
    client, _, complete = workspace
    first, _ = upload_pdf(client, "Study A", FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Study B", SECOND_EVIDENCE)
    other, _ = upload_pdf(client, "Study C", "The unrelated pilot enrolled 10 people.")
    assert client.get("/topics").raise_for_status().json() == []
    assert client.post("/topics", json={"title": "  "}).status_code == 422
    topic = (
        client.post("/topics", json={"title": "  实验样本比较  "})
        .raise_for_status()
        .json()
    )
    assert topic["title"] == "实验样本比较"
    path = f"/topics/{topic['id']}"
    source = {"paper_ids": [first, second, first]}
    for _ in range(2):
        result = client.put(f"{path}/papers", json=source).raise_for_status().json()
        assert {paper["paper_id"] for paper in result["papers"]} == {first, second}
    assert (
        client.put(f"{path}/papers", json={"paper_ids": [other, "unknown"]}).status_code
        == 404
    )
    assert client.get("/topics").json()[0]["paper_count"] == 2

    edit = {"title": "样本与实验设计", "text": "核对两篇的招募条件。", "version": 0}
    assert client.put(path, json=edit).raise_for_status().json()["version"] == 1
    assert client.put(path, json={**edit, "text": "旧草稿"}).status_code == 409
    for paper_id, note in [
        (first, "样本 28 人"),
        (second, "样本 16 人"),
        (other, "其他笔记"),
    ]:
        client.put(
            f"/papers/{paper_id}/notebook", json={"text": note, "version": 0}
        ).raise_for_status()
    client.post(f"/papers/{second}/archive").raise_for_status()
    topic = client.get(path).raise_for_status().json()
    assert {paper["paper_id"]: paper["status"] for paper in topic["papers"]} == {
        first: "ready",
        second: "archived",
    }
    exported = client.get(f"{path}.md").raise_for_status()
    assert exported.headers["content-disposition"].startswith("attachment;")
    assert "样本与实验设计" in exported.text
    assert "核对两篇的招募条件。" in exported.text
    assert "样本 28 人" in exported.text and "样本 16 人" in exported.text
    assert "其他笔记" not in exported.text
    search = f"{path}/search"
    response = client.get(search, params={"q": "核对 招募"}).raise_for_status()
    assert response.headers["cache-control"] == "no-store"
    [hit] = response.json()["results"]
    assert hit["kind"] == "summary" and "招募条件" in hit["snippet"]
    first_page = (
        client.get(search, params={"q": "样本", "limit": 1}).raise_for_status().json()
    )
    second_page = (
        client.get(
            search,
            params={"q": "样本", "limit": 1, "offset": first_page["next_offset"]},
        )
        .raise_for_status()
        .json()
    )
    assert {
        item["paper_id"] for item in first_page["results"] + second_page["results"]
    } == {first, second}
    assert second_page["next_offset"] is None
    assert client.get(search, params={"q": "其他笔记"}).json()["results"] == []

    for _ in range(2):
        assert client.delete(f"{path}/papers/{second}").status_code == 204
    assert "样本 16 人" not in client.get(f"{path}.md").raise_for_status().text
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    assert (
        client.get(f"/papers/{second}/notebook").json()["note"]["text"] == "样本 16 人"
    )
    assert (
        client.get(f"/papers/{first}/notebook").json()["note"]["text"] == "样本 28 人"
    )
    complete.assert_not_called()


def test_location_marker_covers_the_requested_region_of_a_rotated_pdf():
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=600)
        page.draw_rect(pymupdf.Rect(80, 230, 110, 255), fill=(1, 0, 0), color=None)
        page.set_rotation(90)
        data = document.tobytes()

    html = render_pdf_location(
        data,
        1,
        PageRegion(left=345 / 600, top=80 / 400, right=370 / 600, bottom=110 / 400),
        "<PDF title>",
        "/papers/example/pdf#page=1",
    )
    assert "&lt;PDF title&gt;" in html
    png = re.search(r'data:image/png;base64,([^"]+)', html)
    image = pymupdf.Pixmap(b64decode(png[1]))
    css = html.split("#row-marker {", 1)[1].split("}", 1)[0]
    left, top, width, height = [
        float(value) for value in re.findall(r"[\d.]+(?=%)", css)
    ]
    x = round((left + width / 2) * image.width / 100)
    y = round((top + height / 2) * image.height / 100)
    assert image.pixel(x, y) == (255, 0, 0)


@pytest.mark.parametrize("filename", ["scan.pdf", "screenshot.png"])
def test_raster_table_import_cites_the_ocr_row_and_original_page(
    workspace, monkeypatch, tmp_path, filename
):
    client, _, complete = workspace
    # The executable emits OCR coordinates for the same pixels sent by the app.
    tesseract = tmp_path / "tesseract"
    tesseract.write_text(
        """#!/usr/bin/env python3
import struct
import sys

width, height = struct.unpack(">II", sys.stdin.buffer.read()[16:24])
print("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext")
for row, y in enumerate((52, 92, 132), 1):
    for column, x in enumerate((52, 170, 260), 1):
        words = (("Fold", "NOINFO", "Total"), ("Dev", "112", "300"), ("Test", "65", "198"))
        score = 24 if (row, column) == (3, 2) else 97
        if (row, column) == (1, 2) and width > 1600:
            score = 61
        values = (5, 1, row, 1, 1, column, width*x//360, height*y//200,
                  width*38//360, height*12//200, score, words[row-1][column-1])
        print(*values, sep="\t")
""",
        encoding="utf-8",
    )
    tesseract.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    with pymupdf.open() as vector:
        page = vector.new_page(width=360, height=200)
        for y in (40, 80, 120, 160):
            page.draw_line((40, y), (330, y))
        for x in (40, 155, 245, 330):
            page.draw_line((x, 40), (x, 160))
        for y, row in zip(
            (64, 104, 144),
            (("Fold", "NOINFO", "Total"), ("Dev", "112", "300"), ("Test", "65", "198")),
            strict=True,
        ):
            for x, value in zip((52, 170, 260), row, strict=True):
                page.insert_text((x, y), value)
        png = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes("png")
    with pymupdf.open() as scan:
        page = scan.new_page(width=360, height=200)
        page.insert_image(page.rect, stream=png)
        assert not page.get_text()
        pdf = scan.tobytes()

    uploaded = client.post(
        "/paper-imports",
        files={"file": (filename, pdf if filename.endswith(".pdf") else png)},
    )
    assert uploaded.status_code == 202, uploaded.text
    paper_id = uploaded.json()["paper_id"]
    wait_for_job(client, paper_id, "ready")

    row = "Fold: Dev | NOINFO: 112 | Total: 300"

    def answer(**kwargs):
        prompt = kwargs["messages"][1]["content"]
        match = re.search(r"(?m)^\[(E\d+)\][^\n]*OCR[^\n]*\n" + re.escape(row), prompt)
        assert match is not None
        assert "NOINFO: 65" not in prompt
        return model_response(
            claims=[
                {
                    "text": "The OCR row lists 112 claims.",
                    "citations": [{"evidence_id": match[1], "quote": "112"}],
                }
            ]
        )

    complete.side_effect = answer
    response = client.post(
        "/ask",
        json={"question": "What is the Dev NOINFO count?", "paper_ids": [paper_id]},
    )
    assert response.status_code == 200, response.text
    (citation,) = response.json()["citations"]
    assert citation["ocr"] is True
    assert citation["kind"] == "table"
    assert citation["page_number"] == 1
    assert citation["text"] == row
    location = citation["location_url"]
    assert location and "page=1" in location
    boxes = httpx.URL(location).params["box"].split(",")
    assert tuple(map(float, boxes)) == pytest.approx(
        (40 / 360, 80 / 200, 330 / 360, 120 / 200), abs=0.005
    )
    preview = client.get(location)
    assert preview.status_code == 200
    assert 'id="row-marker"' in preview.text
    original = client.get(citation["source_url"])
    assert original.headers["content-type"] == "application/pdf"
    if filename.endswith(".pdf"):
        assert original.content == pdf
    with pymupdf.open(stream=original.content, filetype="pdf") as source:
        assert source.page_count == 1
        assert not source[0].get_text()


@pytest.mark.parametrize(
    ("translation", "expected"),
    [
        ("实验共有 28 名参与者。", "实验共有 28 名参与者。"),
        ("实验共有 29 名参与者。", "28 participants"),
    ],
)
def test_local_model_translates_a_supported_english_answer_to_a_chinese_question(
    workspace, monkeypatch, translation, expected
):
    client, _, complete = workspace
    config = api.LLMConfig().model_copy(update={"api_mode": "mlx"})
    monkeypatch.setattr(api, "LLMConfig", lambda: config)
    paper_id, _ = upload_pdf(client, "Paper", FIRST_EVIDENCE)
    references = [{"evidence_id": "E1", "quote": "28 participants"}]
    complete.side_effect = [
        model_response(query=ENGLISH_QUERY),
        model_response(claims=[{"text": "28 participants", "citations": references}]),
        model_response(translations=[translation]),
    ]

    response = client.post(
        "/ask", json={"question": CHINESE_QUESTION, "paper_ids": [paper_id]}
    )

    assert response.status_code == 200, response.text
    assert response.json()["answer"] == expected
    assert response.json()["claims"][0]["citations"][0]["quote"] == "28 participants"


@pytest.mark.parametrize(
    ("question", "claims", "evidence"),
    [
        (CHINESE_QUESTION, ["共有 28 名参与者。"], [FIRST_EVIDENCE]),
        (
            CHINESE_QUESTION,
            ["第一篇有 28 人。", "第二篇有 16 人。"],
            [FIRST_EVIDENCE, SECOND_EVIDENCE],
        ),
        ("研究的 SHA-256 校验和是什么？", [], [FIRST_EVIDENCE]),
        (ENGLISH_QUERY, ["28 participants."], [FIRST_EVIDENCE]),
    ],
)
def test_question_language_and_pdf_citations(workspace, question, claims, evidence):
    client, encode_query, complete = workspace
    pdfs = dict(
        upload_pdf(client, f"Paper {i}", text) for i, text in enumerate(evidence)
    )
    model_claims = [
        {"text": text, "citations": [{"evidence_id": f"E{i}", "quote": quote}]}
        for i, (text, quote) in enumerate(zip(claims, evidence, strict=bool(claims)), 1)
    ]
    citations = [claim["citations"][0]["evidence_id"] for claim in model_claims]
    answer_data = model_response(claims=model_claims)
    chinese = question != ENGLISH_QUERY
    query = "What is the SHA-256 checksum?" if not citations else ENGLISH_QUERY
    complete.side_effect = (
        [model_response(query=query), answer_data] if chinese else [answer_data]
    )

    response = client.post("/ask", json={"question": question, "paper_ids": list(pdfs)})

    assert response.status_code == 200, response.text
    assert re.fullmatch(
        r"index;dur=\d+\.\d, qa;dur=\d+\.\d, total;dur=\d+\.\d",
        response.headers["Server-Timing"],
    )
    result = response.json()
    assert result["model"] == {"name": "openai/gpt-oss-120b", "connection": "remote"}
    assert result["answer"] == ("\n".join(claims) or "unanswerable")
    assert result["claims"] == [
        {
            "text": claim["text"],
            "citations": [
                {**citation, "precise": True} for citation in claim["citations"]
            ],
        }
        for claim in model_claims
    ]
    assert result["answerable"] is bool(citations)
    encode_query.assert_called_once_with(query)
    assert complete.call_count == (2 if chinese else 1)
    if chinese:
        translation = complete.call_args_list[0].kwargs["messages"]
        assert translation[1]["content"] == question
        assert ("for a single academic paper" in translation[0]["content"]) == (
            len(pdfs) > 1
        )
    messages = complete.call_args.kwargs["messages"]
    assert ("Simplified Chinese" if chinese else "in English") in messages[0]["content"]
    assert question in messages[1]["content"]
    assert {item["evidence_id"] for item in result["citations"]} == set(citations)
    assert {item["text"] for item in result["citations"]} == set(
        evidence if citations else []
    )
    assert {item["paper_id"] for item in result["citations"]} == set(
        pdfs if citations else []
    )
    for item in result["citations"]:
        assert item["page_number"] == 2
        assert item["source_url"].endswith("#page=2")
        source = client.get(item["source_url"])
        assert source.status_code == 200
        assert source.content == pdfs[item["paper_id"]]


def test_comparison_ranks_matching_evidence_from_each_paper_first(workspace):
    client, encode_query, complete = workspace
    first, _ = upload_pdf(
        client, "Paper 1", FIRST_EVIDENCE, first_page_text="Introduction."
    )
    second, _ = upload_pdf(
        client, "Paper 2", SECOND_EVIDENCE, first_page_text="Background."
    )
    complete.side_effect = [
        model_response(query=ENGLISH_QUERY),
        model_response(
            claims=[
                {
                    "text": "第一篇 28 人",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                },
                {
                    "text": "第二篇 16 人",
                    "citations": [{"evidence_id": "E2", "quote": "16 participants"}],
                },
            ]
        ),
    ]

    response = client.post(
        "/ask", json={"question": CHINESE_QUESTION, "paper_ids": [first, second]}
    )

    assert response.status_code == 200, response.text
    assert [
        (item["paper_id"], item["text"]) for item in response.json()["citations"]
    ] == [
        (first, FIRST_EVIDENCE),
        (second, SECOND_EVIDENCE),
    ]
    encode_query.assert_called_once_with(ENGLISH_QUERY)


@pytest.mark.parametrize(
    ("first_value", "second_value", "answerable"),
    [("$12", "8 US dollars", True), ("12", "8", True), ("$12", "18 US dollars", False)],
)
def test_cross_paper_arithmetic_uses_exact_quoted_operands(
    workspace, first_value, second_value, answerable
):
    client, _, complete = workspace
    first_quote = "We offered $12 per participant."
    second_quote = "Each participant was paid 8 US dollars."
    first, _ = upload_pdf(client, "Study A", first_quote)
    second, _ = upload_pdf(client, "Study B", second_quote)
    complete.side_effect = [
        model_response(query="How much was each participant paid?"),
        model_response(
            metric="每位参与者的报酬",
            operands=[
                {"evidence_id": "E1", "quote": first_quote, "value": first_value},
                {"evidence_id": "E2", "quote": second_quote, "value": second_value},
            ],
        ),
    ]
    result = (
        client.post(
            "/ask",
            json={
                "question": "两篇论文每位参与者的报酬相差多少美元？第一篇是第二篇的多少倍？",
                "paper_ids": [first, second],
                "save_to_history": True,
            },
        )
        .raise_for_status()
        .json()
    )
    assert result["answerable"] is answerable
    if answerable:
        assert [
            (step["operation"], step["value"]) for step in result["calculations"]
        ] == [
            ("difference", "4"),
            ("ratio", "1.5"),
        ]
        assert "|12 − 8| = 4" in result["answer"]
        assert "12 ÷ 8 = 1.5" in result["answer"]
        assert [c["paper_id"] for c in result["citations"]] == [first, second]
        assert [c["quote"] for c in result["claims"][0]["citations"]] == [
            first_quote,
            second_quote,
        ]
        [stored] = client.get("/reading-history").raise_for_status().json()["entries"]
        assert stored["result"]["calculations"] == result["calculations"]
    else:
        assert result["calculations"] == []
        assert result["comparison_note"]


@pytest.mark.parametrize(
    ("rows", "question", "expected", "citation_count"),
    [
        (
            (
                ("Result", "APF + MRC", "APF + MRC_S"),
                ("M", "12", "8"),
                ("SD", "2", "1"),
            ),
            "表 1 中 Result 为 M，APF + MRC 和 APF + MRC_S 相差多少？APF + MRC_S 是 APF + MRC 的多少倍？",
            [("difference", "4", ""), ("ratio", "0.66666667", "倍")],
            1,
        ),
        (
            (
                ("Method", "Runtime (ms)", "Score"),
                ("Alpha", "12", "4"),
                ("Beta", "8", "7"),
            ),
            "表 1 的 Runtime 列中，Alpha 和 Beta 相差多少？",
            [("difference", "4", "毫秒")],
            2,
        ),
        (
            (("Result", "Baseline", "Variant"), ("M", "12", "8"), ("SD", "2", "1")),
            "表 1 的 Baseline 列中，Result 的 M 和 SD 相差多少？",
            [],
            0,
        ),
        (
            (
                ("Method", "Runtime (ms)", "Runtime (s)"),
                ("Alpha", "12", "4"),
                ("Beta", "8", "7"),
            ),
            "表 1 的 Alpha 行中，Runtime (ms) 和 Runtime (s) 相差多少？",
            [],
            0,
        ),
        (
            (("Method", "Runtime (ms)", "Control (ms)"), ("Alpha", "12", "4")),
            "表 1 的 Alpha 行中，Runtime (s) 和 Control (ms) 相差多少？",
            [],
            0,
        ),
        (
            (("Result", "Baseline", "Variant"), ("M", "12", "8")),
            "表 1 中 M 行的 Baseline 和 Variant 相差多少？Variant 是 Unknown 的多少倍？",
            [],
            0,
        ),
        (
            (("Method", "Dev / Score", "Dev / Baseline"), ("Alpha", "12", "8")),
            "表 1 的 Alpha 行中，Test / Score 和 Dev / Baseline 相差多少？",
            [],
            0,
        ),
        (
            (("Method", "Dev / Score", "Test / Score"), ("Alpha", "12", "8")),
            "表 1 的 Alpha 行中，Dev / Score 和 Test / Score 相差多少？",
            [("difference", "4", "")],
            1,
        ),
        (
            (
                ("Input", "Overall / Dev.", "Overall / Test"),
                ("Q+Full Text", "29.05", "32.80"),
                ("Q+Full Text w/ scaff.", "28.01", "33.63"),
            ),
            "表 1 的 Overall / Dev. 列中，Q+Full Text 和 Q+Full Text w/ scaff. 相差多少？",
            [("difference", "1.04", "")],
            2,
        ),
        (
            (
                ("Input", "Overall / Dev.", "Overall / Test"),
                ("Q+Full Text", "29.05", "32.80"),
                ("Q+Full Text w/ scaff.", "28.01", "33.63"),
            ),
            "表 1 的 Q+Full Text w/ scaff. 行中，Overall / Dev. 和 Overall / Test 相差多少？",
            [("difference", "5.62", "")],
            1,
        ),
    ],
)
def test_same_table_arithmetic_uses_exact_selected_cells(
    workspace, monkeypatch, rows, question, expected, citation_count
):
    client, _, complete = workspace
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((65, 62), "Table 1: Trial results.")
        row_edges = range(85, 85 + 25 * (len(rows) + 1), 25)
        for y in row_edges:
            page.draw_line((60, y), (470, y))
        for x in (60, 178, 328, 470):
            page.draw_line((x, row_edges[0]), (x, row_edges[-1]))
        for y, row in zip(list(row_edges)[:-1], rows, strict=True):
            for x, value in zip((65, 183, 333), row, strict=True):
                page.insert_text((x, y + 16), value)
        pdf = document.tobytes()
    uploaded = client.post("/papers", files={"file": ("trial.pdf", pdf)})
    paper_id = uploaded.raise_for_status().json()["paper"]["paper_id"]
    embedding_index = Mock(
        side_effect=AssertionError("Table arithmetic loaded the embedding model")
    )
    monkeypatch.setattr(api.PaperRetriever, "from_store", embedding_index)
    complete.side_effect = [
        model_response(query="table 1 trial results"),
        model_response(claims=[]),
    ]

    result = (
        client.post(
            "/ask",
            json={
                "question": question,
                "paper_ids": [paper_id],
                "save_to_history": True,
            },
        )
        .raise_for_status()
        .json()
    )

    assert result["answerable"] is bool(expected)
    assert [
        (s["operation"], s["value"], s["unit"]) for s in result["calculations"]
    ] == expected
    assert len(result["citations"]) == citation_count
    complete.assert_not_called()
    embedding_index.assert_not_called()
    if expected:
        assert all(
            c["kind"] == "table" and c["page_number"] == 1 for c in result["citations"]
        )
        for citation in result["citations"]:
            assert (
                'id="row-marker"'
                in client.get(citation["location_url"]).raise_for_status().text
            )
        if len(expected) == 2:
            assert result["calculations"][1]["expression"] == "8 ÷ 12 ≈ 0.66666667"
            assert "APF + MRC_S" in result["answer"] and "APF + MRC" in result["answer"]
        if "Dev / Score" in question:
            assert (
                "Dev / Score" in result["answer"] and "Test / Score" in result["answer"]
            )
        [stored] = client.get("/reading-history").raise_for_status().json()["entries"]
        assert stored["result"]["calculations"] == result["calculations"]
    else:
        assert result["comparison_note"]


@pytest.mark.parametrize(
    ("first_value", "second_value", "question", "expected"),
    [
        ("95%", "90%", "两篇准确率的差值是多少？", ("5", "个百分点", False)),
        ("12%", "8%", "第二篇是第一篇的多少倍？", ("0.66666667", "倍", True)),
        ("12%", "0%", "第一篇是第二篇的多少倍？", None),
        ("12 seconds", "8 minutes", "两篇研究的持续时间相差多少？", None),
    ],
)
def test_arithmetic_reports_precision_units_and_invalid_inputs(
    workspace, first_value, second_value, question, expected
):
    client, _, complete = workspace
    first_quote = f"The reported value was {first_value}."
    second_quote = f"The reported value was {second_value}."
    first, _ = upload_pdf(client, "Study A", first_quote)
    second, _ = upload_pdf(client, "Study B", second_quote)
    complete.side_effect = [
        model_response(query="What was the reported value?"),
        model_response(
            metric="测量指标",
            operands=[
                {"evidence_id": "E1", "quote": first_quote, "value": first_value},
                {"evidence_id": "E2", "quote": second_quote, "value": second_value},
            ],
        ),
    ]
    result = (
        client.post("/ask", json={"question": question, "paper_ids": [first, second]})
        .raise_for_status()
        .json()
    )
    if expected is None:
        assert not result["answerable"]
        assert result["calculations"] == []
        assert result["comparison_note"]
    else:
        [step] = result["calculations"]
        assert (step["value"], step["unit"], step["approximate"]) == expected


@pytest.mark.parametrize(("mode", "status"), [("mlx", 200), ("openai", 502)])
@pytest.mark.parametrize(
    ("initial_number", "focused_miss"), [(28, False), (28, True), (41, False)]
)
def test_invalid_comparison_retries_only_in_mlx_mode(
    workspace, monkeypatch, mode, status, initial_number, focused_miss
):
    client, encode_query, complete = workspace
    config = api.LLMConfig().model_copy(update={"api_mode": mode})
    monkeypatch.setattr(api, "LLMConfig", lambda: config)
    first, _ = upload_pdf(
        client, "Paper 1", FIRST_EVIDENCE, extra_pages=("Introduction.", "Methods.")
    )
    second, _ = upload_pdf(
        client, "Paper 2", SECOND_EVIDENCE, extra_pages=("Background.", "Conclusion.")
    )
    first_claim = {
        "text": "第一篇有 28 人。",
        "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
    }
    second_claim = {
        "text": "第二篇有 16 人。",
        "citations": [{"evidence_id": "E2", "quote": "16 participants"}],
    }
    replies = [
        model_response(query=ENGLISH_QUERY),
        model_response(
            claims=[{**first_claim, "text": f"第一篇有 {initial_number} 人。"}]
        ),
    ]
    if focused_miss:
        replies.append(model_response(claims=[first_claim]))
    replies.append(model_response(claims=[first_claim, second_claim]))
    complete.side_effect = replies

    response = client.post(
        "/ask", json={"question": CHINESE_QUESTION, "paper_ids": [first, second]}
    )

    assert response.status_code == status, response.text
    encode_query.assert_called_once_with(ENGLISH_QUERY)
    if mode == "mlx":
        assert complete.call_count == (4 if focused_miss else 3)
        full, *focused = [
            call.kwargs["messages"][1]["content"]
            for call in complete.call_args_list[1:]
        ]
        evidence_header = re.compile(r"^\[E\d+\] Paper:", re.MULTILINE)
        assert len(evidence_header.findall(full)) == 6
        assert all(
            len(evidence_header.findall(context)) == (4 if initial_number == 28 else 6)
            for context in focused
        )
        assert (
            "cannot support a total"
            in complete.call_args.kwargs["messages"][0]["content"]
        ) == (initial_number == 41 or focused_miss)
        assert [item["paper_id"] for item in response.json()["citations"]] == [
            first,
            second,
        ]
    else:
        assert complete.call_count == 2
        expected = (
            "answer_validation_failed"
            if initial_number == 28
            else "numeric_evidence_unverified"
        )
        assert response.headers[QA_ERROR_HEADER] == expected


def test_comparison_identifies_the_paper_missing_from_context(workspace, monkeypatch):
    client, _, complete = workspace
    first, _ = upload_pdf(client, "Paper 1", FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Paper 2", SECOND_EVIDENCE)
    monkeypatch.setattr(
        ContextBudget,
        "for_comparison",
        classmethod(
            lambda cls, max_completion_tokens: cls(
                target_context_tokens=15, max_completion_tokens=max_completion_tokens
            )
        ),
    )
    complete.return_value = model_response(query=ENGLISH_QUERY)

    response = client.post(
        "/ask", json={"question": CHINESE_QUESTION, "paper_ids": [first, second]}
    )

    assert response.status_code == 200
    assert response.json()["missing_papers"] == [
        {"paper_id": second, "title": "Paper 2"}
    ]
    assert response.json()["claims"] == response.json()["citations"] == []
    complete.assert_called_once()


@pytest.mark.parametrize(
    ("failure", "status", "code", "retry_after"),
    [
        ("connection", 502, "model_unavailable", None),
        ("timeout", 504, "model_timeout", None),
        ("rate limit", 429, "model_rate_limited", "15"),
        ("invalid retry header", 429, "model_rate_limited", None),
        ("request rejected", 502, "model_request_rejected", None),
        ("invalid translation", 502, "model_invalid_response", None),
        ("truncated", 502, "model_response_truncated", None),
    ],
)
def test_chinese_query_distinguishes_model_failures(
    workspace, failure, status, code, retry_after
):
    client, encode_query, complete = workspace
    paper_id, _ = upload_pdf(client, "Paper", FIRST_EVIDENCE)
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    if failure == "connection":
        complete.side_effect = APIConnectionError(request=request)
    elif failure == "timeout":
        complete.side_effect = APITimeoutError(request=request)
    elif failure in {"rate limit", "invalid retry header", "request rejected"}:
        headers = {"Retry-After": "15" if failure == "rate limit" else "later"}
        complete.side_effect = APIStatusError(
            "private upstream detail",
            response=httpx.Response(
                400 if failure == "request rejected" else 429,
                headers=headers,
                request=request,
            ),
            body=None,
        )
    elif failure == "truncated":
        reply = model_response(query=ENGLISH_QUERY)
        reply.choices[0].finish_reason = "length"
        complete.return_value = reply
    else:
        complete.return_value = model_response(query="  ")

    response = client.post(
        "/ask", json={"question": CHINESE_QUESTION, "paper_ids": [paper_id]}
    )

    assert response.status_code == status
    assert response.headers[QA_ERROR_HEADER] == code
    assert response.headers.get("Retry-After") == retry_after
    assert isinstance(response.json()["detail"], str)
    assert "private upstream detail" not in response.text
    complete.assert_called_once()
    encode_query.assert_not_called()


def test_serves_the_chinese_workspace():
    client = TestClient(workspace_app)
    response = client.get("/", follow_redirects=True)
    styles = client.get("/workspace/styles.css")
    script = client.get("/workspace/app.js")
    image = client.get("/workspace/art.webp")

    assert response.status_code == 200
    assert response.url.path == "/workspace"
    assert 'data-question="所选论文的用户实验各有多少名参与者？"' in response.text
    assert (
        'accept=".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg"'
        in response.text
    )
    assert styles.status_code == 200
    assert styles.headers["content-type"].startswith("text/css")
    assert script.status_code == 200
    assert script.headers["content-type"].startswith("application/javascript")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/webp"


@pytest.mark.parametrize(
    ("url", "connection"),
    [
        ("http://127.0.0.1:8012/v1", "loopback"),
        ("http://[::1]:8012/v1", "loopback"),
        ("http://localhost:8012/v1", "loopback"),
        ("https://example.invalid/v1", "remote"),
    ],
)
def test_model_status_reports_only_model_and_connection(
    workspace, monkeypatch, url, connection
):
    client, _, complete = workspace
    config = api.LLMConfig().model_copy(update={"base_url": AnyHttpUrl(url)})
    monkeypatch.setattr(api, "LLMConfig", lambda: config)

    response = client.get("/model")

    assert response.status_code == 200
    assert response.json() == {"name": config.model, "connection": connection}
    assert response.headers["Cache-Control"] == "no-store"
    complete.assert_not_called()


def wait_for_job(client, paper_id, status, attempts=1):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        job = client.get(f"/paper-imports/{paper_id}").json()
        if job["status"] == status and job["attempts"] == attempts:
            return job
        sleep(0.02)
    pytest.fail(f"Import did not reach {status}: {job}")


def test_queued_import_does_not_block_an_existing_paper_question(
    workspace, monkeypatch
):
    client, _, complete = workspace
    ready, _ = upload_pdf(client, "Existing", FIRST_EVIDENCE)
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), SECOND_EVIDENCE)
        pdf = document.tobytes()

    started, release = Event(), Event()
    import_pdf = api.import_paper_pdf

    def block_background_import(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return import_pdf(*args, **kwargs)

    monkeypatch.setattr(api, "import_paper_pdf", block_background_import)
    complete.return_value = model_response(
        claims=[
            {
                "text": "28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )
    queued = client.post("/paper-imports", files={"file": ("New paper.pdf", pdf)})
    assert queued.status_code == 202
    paper_id = queued.json()["paper_id"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            assert started.wait(3)
            duplicate = client.post(
                "/paper-imports", files={"file": ("Duplicate.pdf", pdf)}
            )
            assert duplicate.json()["paper_id"] == paper_id
            assert duplicate.json()["status"] == "indexing"
            ask = executor.submit(
                client.post,
                "/ask",
                json={"question": ENGLISH_QUERY, "paper_ids": [ready]},
            )
            assert ask.result(timeout=2).json()["answer"] == "28 participants."
        finally:
            release.set()

    wait_for_job(client, paper_id, "ready")
    assert client.get(f"/papers/{paper_id}").json()["title"] == "New paper"
    assert client.get(f"/papers/{paper_id}/pdf").content == pdf
    assert len(client.get("/paper-imports").json()) == 1


def test_failed_queued_import_persists_and_can_be_retried(workspace):
    client, _, _ = workspace
    incoming = client.post(
        "/paper-imports", files={"file": ("invalid.pdf", b"not a pdf")}
    ).json()
    paper_id = incoming["paper_id"]
    failed = wait_for_job(client, paper_id, "failed")
    assert failed["error"]
    assert client.post(f"/paper-imports/{paper_id}/retry").status_code == 202
    wait_for_job(client, paper_id, "failed", attempts=2)
    assert client.get(f"/papers/{paper_id}").status_code == 404


def test_rejects_oversized_pdf_before_enqueuing(workspace, monkeypatch):
    client, _, _ = workspace
    monkeypatch.setattr("paper_rag.api.uploads.MAX_UPLOAD_BYTES", 5)
    response = client.post("/paper-imports", files={"file": ("large.pdf", b"bigger")})
    assert response.status_code == 413
    assert client.get("/paper-imports").json() == []


def test_archiving_hides_a_paper_from_questions_and_can_be_reversed(workspace):
    client, _, _ = workspace
    paper_id, pdf = upload_pdf(client, "Paper", FIRST_EVIDENCE)
    assert client.post(f"/papers/{paper_id}/archive").json()["status"] == "archived"
    assert client.get("/papers").json() == []
    assert client.get("/papers?include_archived=true").json()[0]["status"] == "archived"
    assert client.get(f"/papers/{paper_id}/pdf").content == pdf
    response = client.post(
        "/ask", json={"question": ENGLISH_QUERY, "paper_ids": [paper_id]}
    )
    assert response.status_code == 409
    assert client.post(f"/papers/{paper_id}/restore").json()["status"] == "ready"


def test_failed_rebuild_keeps_the_published_index_until_success(
    workspace, monkeypatch, tmp_path
):
    client, _, _ = workspace
    paper_id, pdf = upload_pdf(client, "Paper v1", FIRST_EVIDENCE)
    library = PaperLibrary(tmp_path / "library.db")
    [original] = library.list_papers()
    import_pdf = api.import_paper_pdf

    def fail_rebuild(*args, **kwargs):
        raise RuntimeError("simulated encoder failure")

    with monkeypatch.context() as patch:
        patch.setattr(api, "import_paper_pdf", fail_rebuild)
        accepted = client.post(f"/papers/{paper_id}/reindex")
        assert accepted.json()["kind"] == "rebuild"
        wait_for_job(client, paper_id, "failed")
        assert library.list_papers() == [original]

    monkeypatch.setattr(api, "import_paper_pdf", import_pdf)
    assert client.post(f"/paper-imports/{paper_id}/retry").status_code == 202
    wait_for_job(client, paper_id, "ready", attempts=2)
    [updated] = library.list_papers()
    assert updated.index_dir != original.index_dir
    assert client.get(f"/papers/{paper_id}/pdf").content == pdf


def test_restored_library_serves_archived_paper_from_new_data_directory(
    workspace, tmp_path, monkeypatch
):
    client, _, _ = workspace
    paper_id, pdf = upload_pdf(client, "Archived paper", FIRST_EVIDENCE)
    client.post(f"/papers/{paper_id}/archive")
    backup = tmp_path / "backup"
    restored = tmp_path / "restored"
    assert backup_library(tmp_path / "library.db", backup) == {
        "papers": 1,
        "indexes": 1,
        "jobs": 0,
    }
    renamed_backup = backup.rename(tmp_path / "moved-backup")
    assert restore_library(renamed_backup, restored)["indexes"] == 1

    monkeypatch.setenv("PAPERPILOT_DATA_DIR", str(restored))
    with TestClient(create_app(process_imports=False)) as recovered:
        assert recovered.get("/papers").json() == []
        archived = recovered.get("/papers?include_archived=true").json()
        assert archived[0]["status"] == "archived"
        assert recovered.get(f"/papers/{paper_id}/pdf").content == pdf
        assert recovered.post(f"/papers/{paper_id}/restore").json()["status"] == "ready"


def test_ask_scopes_a_chinese_question_to_the_only_explicit_title(workspace):
    client, encode_query, complete = workspace
    title = "Non-Euclidean Portal Reset"
    first, _ = upload_pdf(client, title, FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Multi-user Reset Controller", SECOND_EVIDENCE)
    complete.side_effect = [
        model_response(query="number of study participants"),
        model_response(
            claims=[
                {
                    "text": "这篇论文有 28 名参与者。",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                }
            ]
        ),
    ]
    question = f"《{title}》有多少名参与者？只回答这篇。"

    response = client.post(
        "/ask", json={"question": question, "paper_ids": [second, first]}
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["paper_scope"] == [{"paper_id": first, "title": title}]
    assert [citation["paper_id"] for citation in result["citations"]] == [first]
    assert title not in complete.call_args_list[0].kwargs["messages"][1]["content"]
    assert title in complete.call_args_list[1].kwargs["messages"][1]["content"]
    encode_query.assert_called_once_with("number of study participants")


def test_named_comparison_searches_for_shared_evidence_in_both_papers(workspace):
    client, _, complete = workspace
    title = "Non-Euclidean Portal Reset"
    first, _ = upload_pdf(client, title, FIRST_EVIDENCE)
    second, _ = upload_pdf(client, "Multi-user Reset Controller", SECOND_EVIDENCE)
    complete.side_effect = [
        model_response(query="study participants count"),
        model_response(
            claims=[
                {
                    "text": "第一篇有 28 名参与者。",
                    "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
                },
                {
                    "text": "MRC 有 16 名参与者。",
                    "citations": [{"evidence_id": "E2", "quote": "16 participants"}],
                },
            ]
        ),
    ]
    question = f"《{title}》与 MRC 的参与者人数是多少？请给出原文引用。"

    response = client.post(
        "/ask", json={"question": question, "paper_ids": [first, second]}
    )

    assert response.status_code == 200, response.text
    assert {cite["paper_id"] for cite in response.json()["citations"]} == {
        first,
        second,
    }
    retrieval_input = complete.call_args_list[0].kwargs["messages"][1]["content"]
    assert "参与者人数" in retrieval_input
    assert title not in retrieval_input and "MRC" not in retrieval_input
    assert question in complete.call_args_list[1].kwargs["messages"][1]["content"]


def test_reading_history_is_opt_in_searchable_and_restored(
    workspace, tmp_path, monkeypatch
):
    client, _, complete = workspace
    paper_id, pdf = upload_pdf(client, "Portal Reset Study", FIRST_EVIDENCE)
    complete.return_value = model_response(
        claims=[
            {
                "text": "There were 28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )
    payload = {"question": "How many people participated?", "paper_ids": [paper_id]}
    assert client.post("/ask", json=payload).status_code == 200
    assert client.get("/reading-history").json() == {"entries": [], "next_before": None}
    first = client.post("/ask", json={**payload, "save_to_history": True}).json()
    assert first["history_id"] is not None
    topic = client.post("/topics", json={"title": "用户实验"}).raise_for_status().json()
    topic_id = topic["id"]
    scoped = {**payload, "topic_id": topic_id, "save_to_history": True}
    calls = complete.call_count
    assert client.post("/ask", json=scoped).status_code == 409
    assert complete.call_count == calls
    client.put(
        f"/topics/{topic_id}/papers", json={"paper_ids": [paper_id]}
    ).raise_for_status()
    assert (
        client.post(
            "/ask",
            json={**scoped, "question": "Who enrolled?"},
        )
        .raise_for_status()
        .json()["history_id"]
        > first["history_id"]
    )

    recent = client.get("/reading-history?limit=1").raise_for_status().json()
    assert recent["entries"][0]["question"] == "Who enrolled?"
    assert recent["entries"][0]["result"]["topic"] == {
        "id": topic_id,
        "title": "用户实验",
    }
    assert (
        client.get(f"/reading-history?topic_id={topic_id}").json()["entries"]
        == recent["entries"]
    )
    assert (
        client.get(f"/reading-history?topic_id={topic_id}&q=participated").json()[
            "entries"
        ]
        == []
    )
    older = (
        client.get(f"/reading-history?before={recent['next_before']}")
        .raise_for_status()
        .json()
    )
    assert older["next_before"] is None
    assert [item["id"] for item in older["entries"]] == [first["history_id"]]
    assert client.get("/reading-history?q=portal+reset").json()["entries"] == [
        *recent["entries"],
        *older["entries"],
    ]
    assert (
        client.get("/reading-history?q=participated").json()["entries"]
        == older["entries"]
    )

    client.post(f"/papers/{paper_id}/archive").raise_for_status()
    backup = tmp_path / "history-backup"
    restored = tmp_path / "restored-history"
    backup_library(tmp_path / "library.db", backup)
    restore_library(backup, restored)
    monkeypatch.setenv("PAPERPILOT_DATA_DIR", str(restored))

    with TestClient(
        create_app(process_imports=False), base_url="http://other-workbench:8002"
    ) as recovered:
        path = f"/reading-history?topic_id={topic_id}"
        [topic_entry] = recovered.get(path).raise_for_status().json()["entries"]
        assert topic_entry["question"] == "Who enrolled?"
        [entry] = (
            recovered.get("/reading-history?q=participated")
            .raise_for_status()
            .json()["entries"]
        )
        assert entry["result"]["paper_scope"] == [
            {"paper_id": paper_id, "title": "Portal Reset Study"}
        ]
        [citation] = entry["result"]["citations"]
        assert citation["source_url"] == f"/papers/{paper_id}/pdf#page=2"
        assert recovered.get(citation["source_url"]).content == pdf
        recovered.put(
            f"/topics/{topic_id}",
            json={"title": "改名后的专题", "text": "", "version": 0},
        ).raise_for_status()
        [renamed] = recovered.get(path).raise_for_status().json()["entries"]
        assert renamed["result"]["topic"]["title"] == "改名后的专题"
        assert recovered.delete(f"/topics/{topic_id}").status_code == 204
        assert recovered.get(path).status_code == 404
        global_entries = (
            recovered.get("/reading-history").raise_for_status().json()["entries"]
        )
        assert len(global_entries) == 2 and global_entries[0]["result"]["topic"] is None


def test_follow_up_resolves_a_saved_question_and_retrieves_fresh_evidence(workspace):
    client, encode_query, complete = workspace
    first, _ = upload_pdf(
        client, "Portal Reset Study", FIRST_EVIDENCE + " Each participant received $12."
    )
    second, _ = upload_pdf(client, "Reset Controller Study", SECOND_EVIDENCE)
    initial_question = "How many people took part in the user study?"
    count = model_response(
        claims=[
            {
                "text": "There were 28 participants.",
                "citations": [{"evidence_id": "E1", "quote": "28 participants"}],
            }
        ]
    )
    amount = model_response(
        claims=[
            {
                "text": "They received $12 each.",
                "citations": [
                    {"evidence_id": "E1", "quote": "Each participant received $12."}
                ],
            }
        ]
    )
    standalone = "How much did each participant receive for the user study?"
    complete.side_effect = [
        count,
        model_response(question=standalone),
        amount,
        model_response(question=standalone),
        amount,
    ]
    topic = (
        client.post("/topics", json={"title": "样本与报酬"}).raise_for_status().json()
    )
    topic_id = topic["id"]
    client.put(
        f"/topics/{topic_id}/papers", json={"paper_ids": [first]}
    ).raise_for_status()
    selection = {"paper_ids": [first], "save_to_history": True}
    initial = (
        client.post(
            "/ask",
            json={**selection, "question": initial_question, "topic_id": topic_id},
        )
        .raise_for_status()
        .json()
    )
    parent = initial["history_id"]
    question = "How much did they receive each?"
    payload = {**selection, "question": question, "follow_up_to": parent}

    missing = client.post("/ask", json={**payload, "follow_up_to": parent + 1})
    assert missing.status_code == 404
    extra = client.post("/ask", json={**payload, "paper_ids": [first, second]})
    assert extra.status_code == 409
    other = client.post("/topics", json={"title": "独立专题"}).raise_for_status().json()
    client.put(
        f"/topics/{other['id']}/papers", json={"paper_ids": [first]}
    ).raise_for_status()
    assert (
        client.post("/ask", json={**payload, "topic_id": other["id"]}).status_code
        == 409
    )
    assert complete.call_count == 1
    answer = client.post("/ask", json=payload).raise_for_status().json()
    assert answer["follow_up"] == {"history_id": parent, "question": initial_question}
    assert answer["topic"] == {"id": topic_id, "title": "样本与报酬"}
    assert answer["resolved_question"] == standalone
    assert (
        answer["claims"][0]["citations"][0]["quote"] == "Each participant received $12."
    )
    assert answer["citations"][0]["paper_id"] == first
    encode_query.assert_called_with(standalone)

    rewritten = json.loads(complete.call_args_list[1].kwargs["messages"][1]["content"])
    assert rewritten["previous_question"] == initial_question
    assert rewritten["previous_answer"] == "There were 28 participants."
    assert "citations" not in rewritten
    assert rewritten["follow_up"] == question
    assert standalone in complete.call_args_list[2].kwargs["messages"][1]["content"]

    following = (
        client.post(
            "/ask",
            json={
                **payload,
                "question": "What was that amount?",
                "follow_up_to": answer["history_id"],
            },
        )
        .raise_for_status()
        .json()
    )
    assert following["follow_up"]["question"] == question
    latest_context = json.loads(
        complete.call_args_list[3].kwargs["messages"][1]["content"]
    )
    assert latest_context["previous_question"] == standalone
    history = (
        client.get("/reading-history?limit=1").raise_for_status().json()["entries"][0]
    )
    assert history["result"]["follow_up"] == following["follow_up"]
    scoped_history = (
        client.get(f"/reading-history?topic_id={topic_id}&limit=2")
        .raise_for_status()
        .json()
    )
    assert [entry["id"] for entry in scoped_history["entries"]] == [
        following["history_id"],
        answer["history_id"],
    ]
    assert scoped_history["next_before"] == answer["history_id"]
    client.delete(f"/topics/{topic_id}/papers/{first}").raise_for_status()
    assert client.post("/ask", json=payload).status_code == 409
    assert (
        len(client.get(f"/reading-history?topic_id={topic_id}").json()["entries"]) == 3
    )


def test_follow_up_rejects_an_unresolved_reference_or_language_change(workspace):
    client, encode_query, complete = workspace
    paper_id, _ = upload_pdf(client, "Portal Reset Study", FIRST_EVIDENCE)
    complete.side_effect = [
        model_response(claims=[]),
        model_response(question=None),
        model_response(question="A question in the wrong language"),
    ]
    selection = {"paper_ids": [paper_id], "save_to_history": True}
    parent = (
        client.post(
            "/ask",
            json={
                **selection,
                "question": "When did the study end?",
            },
        )
        .raise_for_status()
        .json()["history_id"]
    )
    follow_up = {**selection, "question": "那它呢？", "follow_up_to": parent}

    invalid = client.post("/ask", json=follow_up)
    assert invalid.status_code == 422
    assert "指的对象" in invalid.json()["detail"]
    wrong_language = client.post("/ask", json=follow_up)
    assert wrong_language.status_code == 502
    assert wrong_language.headers[QA_ERROR_HEADER] == "model_invalid_response"
    assert encode_query.call_count == 1
    assert len(client.get("/reading-history").raise_for_status().json()["entries"]) == 1
