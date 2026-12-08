import argparse
import json
import math
import os
import re
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, sleep
from urllib.parse import urljoin

import httpx

import paper_rag
from paper_rag.data.library_snapshot import backup_library, restore_library
from paper_rag.data.storage import DATABASE_NAME
from paper_rag.evaluation.pdf_qa_evaluator import (
    Suite,
    run_pending_cases,
    summarize,
    validate_references,
)
from paper_rag.generation.answer_parser import numeric_values

ROOT = Path(__file__).resolve().parents[1]
PDFS = ROOT / "paper_pdf"
SUITE = ROOT / "data" / "benchmarks" / "pdf_qa_zh_v1.json"
LISTENING = re.compile(r"Uvicorn running on http://127\.0\.0\.1:(\d+)")


class AcceptanceError(RuntimeError):
    pass


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise AcceptanceError(detail)


def git_revision() -> dict:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"revision": revision, "tracked_changes": bool(changes)}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "tracked_changes": None}


class Report:
    def __init__(self, directory: Path) -> None:
        self.path = directory / "report.json"
        self.data = {
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            **git_revision(),
            "stages": [],
            "qa_cases": [],
        }
        self.write()

    def write(self) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(self.path)

    @contextmanager
    def stage(self, name: str) -> Iterator[dict]:
        entry = {"name": name, "status": "running", "details": {}}
        self.data["stages"].append(entry)
        self.write()
        started = monotonic()
        print(f"正在验收 {name}", flush=True)
        try:
            yield entry["details"]
        except (Exception, KeyboardInterrupt) as error:
            entry.update(status="failed", error=str(error) or type(error).__name__)
            raise
        else:
            entry["status"] = "pass"
        finally:
            entry["seconds"] = round(monotonic() - started, 2)
            self.write()


def call(client: httpx.Client, method: str, path: str, **kwargs) -> httpx.Response:
    response = client.request(method, path, **kwargs)
    if not response.is_success:
        code = response.headers.get("X-PaperPilot-Error")
        suffix = f" ({code})" if code else ""
        raise AcceptanceError(
            f"{method} {path} returned HTTP {response.status_code}{suffix}"
        )
    return response


@contextmanager
def workspace(data_dir: Path, log: Path) -> Iterator[httpx.Client]:
    scripts = Path(sysconfig.get_path("scripts"))
    entry = scripts / ("paper-rag.exe" if os.name == "nt" else "paper-rag")
    with log.open("wb") as output:
        process = subprocess.Popen(
            [
                str(entry),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--data-dir",
                str(data_dir),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = monotonic() + 40
            while monotonic() < deadline:
                require(
                    process.poll() is None,
                    f"PaperPilot exited during startup. See {log.name}.",
                )
                if match := LISTENING.search(
                    log.read_text(encoding="utf-8", errors="replace")
                ):
                    break
                sleep(0.15)
            else:
                raise AcceptanceError(f"PaperPilot startup timed out. See {log.name}.")
            with httpx.Client(
                base_url=f"http://127.0.0.1:{match[1]}",
                timeout=120,
                trust_env=False,
            ) as client:
                yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def verify_workspace(client: httpx.Client) -> dict:
    page = call(client, "GET", "/workspace")
    require(
        all(value in page.text for value in ("PaperPilot", "研究专题", "搜索专题")),
        "The installed workspace is missing the reading interface.",
    )
    art = call(client, "GET", "/workspace/art.webp")
    require(
        art.headers.get("Content-Type") == "image/webp",
        "The workspace image is unavailable.",
    )
    return call(client, "GET", "/model").json()


def verify_import(client: httpx.Client, suite: Suite, timeout: float) -> dict:
    ready = set()
    for paper in suite.papers.values():
        with (PDFS / paper.filename).open("rb") as source:
            upload = call(
                client,
                "POST",
                "/paper-imports",
                files={"file": (paper.filename, source, "application/pdf")},
            ).json()
        require(
            upload["paper_id"] == paper.paper_id,
            "The imported PDF fingerprint differs.",
        )
        ready.add(paper.paper_id)
    deadline = monotonic() + timeout
    while ready and monotonic() < deadline:
        for paper_id in list(ready):
            job = call(client, "GET", f"/paper-imports/{paper_id}").json()
            require(
                job["status"] != "failed",
                f"Import failed for {job['filename']}. See workspace.log.",
            )
            if job["status"] == "ready":
                ready.remove(paper_id)
        if ready:
            sleep(0.5)
    require(
        not ready, f"Timed out waiting for {len(ready)} PDF imports. See workspace.log."
    )
    papers = call(client, "GET", "/papers").json()
    expected = {paper.paper_id for paper in suite.papers.values()}
    require(
        {paper["paper_id"] for paper in papers if paper["status"] == "ready"}
        == expected,
        "The isolated library is missing an indexed PDF.",
    )
    return {"papers": len(expected)}


def verify_qa(
    client: httpx.Client, suite: Suite, report: Report, details: dict
) -> None:
    for record, retry_after in run_pending_cases(
        client, suite.cases, suite.papers, set(), 0
    ):
        report.data["qa_cases"].append(record)
        if retry_after:
            details["retry_after"] = retry_after.isoformat()
        report.write()
        print(
            f"{record['outcome']}  {record['id']}  {record['seconds']:.2f}s", flush=True
        )
    totals = summarize(report.data["qa_cases"])
    details.update(totals, expected=len(suite.cases))
    require(
        totals["pass"] == len(suite.cases),
        f"Chinese QA passed {totals['pass']}/{len(suite.cases)} cases. See qa_cases in report.json.",
    )


@dataclass(frozen=True)
class TopicProof:
    topic_id: int
    paper_id: str
    parent_id: int
    follow_up_id: int
    location: str


def prepare_topic(client: httpx.Client, suite: Suite) -> TopicProof:
    title = "发布验收 · 原文证据"
    mrc = suite.papers["mrc"].paper_id
    topic = call(client, "POST", "/topics", json={"title": title}).json()
    path = f"/topics/{topic['id']}"
    call(
        client,
        "PUT",
        f"{path}/papers",
        json={"paper_ids": [paper.paper_id for paper in suite.papers.values()]},
    )
    call(
        client,
        "PUT",
        f"/papers/{mrc}/notebook",
        json={"text": "核对重置次数", "version": 0},
    )
    scope = {"paper_ids": [mrc], "topic_id": topic["id"], "save_to_history": True}
    first = call(
        client,
        "POST",
        "/ask",
        json={
            **scope,
            "question": "MRC 论文表 5 中，Result 为 M 的一行，APF + MRC 对应的平均重置次数是多少？请用一句中文回答。",
        },
    ).json()
    require(
        first["answerable"]
        and (Decimal("1955.79"), "") in numeric_values(first["answer"])
        and first["history_id"] is not None,
        "The first topic question is missing its verified value.",
    )
    follow_up = call(
        client,
        "POST",
        "/ask",
        json={
            **scope,
            "question": "那 APF + MRC_S 呢？",
            "follow_up_to": first["history_id"],
        },
    ).json()
    require(
        follow_up["answerable"]
        and (Decimal("2612.86"), "") in numeric_values(follow_up["answer"])
        and follow_up["history_id"] is not None,
        "The subsequent topic question is missing its verified value.",
    )
    citation = next(
        (
            item
            for item in follow_up["citations"]
            if item["kind"] == "table"
            and item["paper_id"] == mrc
            and item["page_number"] == 8
            and item["location_url"]
            and (Decimal("2612.86"), "") in numeric_values(item["text"])
        ),
        None,
    )
    if citation is None:
        raise AcceptanceError(
            "The follow-up did not supply the expected PDF table row."
        )
    bookmark = call(
        client,
        "POST",
        f"/reading-history/{follow_up['history_id']}/bookmarks/{citation['evidence_id']}",
    ).json()
    source = call(client, "POST", f"{path}/evidence/{bookmark['id']}").json()
    call(
        client,
        "PUT",
        path,
        json={
            "title": title,
            "text": f"APF + MRC_S 为 2612.86〔证据 {source['number']}〕。",
            "version": 0,
        },
    )
    return TopicProof(
        topic["id"],
        mrc,
        first["history_id"],
        follow_up["history_id"],
        citation["location_url"],
    )


def verify_topic(client: httpx.Client, proof: TopicProof) -> dict:
    scoped = call(
        client, "GET", "/reading-history", params={"topic_id": proof.topic_id}
    ).json()
    entries = scoped["entries"]
    require(
        [item["id"] for item in entries] == [proof.follow_up_id, proof.parent_id],
        "The topic conversation was not preserved.",
    )
    require(
        entries[0]["result"]["follow_up"]["history_id"] == proof.parent_id,
        "The follow-up lost its original question.",
    )
    notebook = call(client, "GET", f"/papers/{proof.paper_id}/notebook").json()
    require(
        notebook["note"]["text"] == "核对重置次数" and len(notebook["bookmarks"]) == 1,
        "The original paper note or bookmark was lost.",
    )
    path = f"/topics/{proof.topic_id}"
    hits = call(
        client, "GET", f"{path}/search", params={"q": "ＡＰＦ ２６１２.８６"}
    ).json()["results"]
    require(
        [hit["kind"] for hit in hits] == ["summary", "summary_evidence"],
        "Topic search did not find both the summary and attached evidence.",
    )
    require(
        hits[1]["location_url"] == proof.location,
        "The topic evidence lost its PDF row locator.",
    )
    export = call(client, "GET", f"{path}.md").text
    require(
        urljoin(str(client.base_url), proof.location) in export,
        "The exported link does not point to the running workbench.",
    )
    marker = call(client, "GET", proof.location)
    require(
        'id="row-marker"' in marker.text, "The original PDF table row is unavailable."
    )
    return {
        "history_entries": len(entries),
        "search_hits": len(hits),
        "table_page": hits[1]["page_number"],
    }


def verify_reading_position(
    client: httpx.Client, paper_id: str, page_number: int
) -> dict:
    path = f"/papers/{paper_id}"
    notebook = call(client, "GET", f"{path}/notebook").json()
    library = call(client, "GET", "/papers").json()
    paper = next(item for item in library if item["paper_id"] == paper_id)
    require(
        notebook.get("reading_page") == paper.get("reading_page") == page_number,
        "The notebook and library lost the saved PDF reading page.",
    )
    return {"reading_page": page_number}


def verify_release(directory: Path, report: Report, timeout: float) -> None:
    library = directory / "library"
    with ExitStack() as stack:
        with report.stage("workspace") as details:
            client = stack.enter_context(
                workspace(library, directory / "workspace.log")
            )
            details.update(
                model=verify_workspace(client),
                version=version("paper-rag"),
                python=sys.version.split()[0],
                installed_package=not Path(paper_rag.__file__)
                .resolve()
                .is_relative_to(ROOT / "src"),
            )
        with report.stage("import") as details:
            raw = SUITE.read_bytes()
            suite = Suite.model_validate_json(raw)
            validate_references(suite, PDFS)
            details.update(
                suite_sha256=sha256(raw).hexdigest(),
                **verify_import(client, suite, timeout),
            )
        with report.stage("chinese_qa") as details:
            verify_qa(client, suite, report, details)
        with report.stage("reading_position") as details:
            reading_paper = suite.papers["mrc"].paper_id
            reading_page = 8
            call(
                client,
                "PUT",
                f"/papers/{reading_paper}/reading-position",
                json={"page_number": reading_page},
            )
            details.update(verify_reading_position(client, reading_paper, reading_page))
        with report.stage("research_topic") as details:
            proof = prepare_topic(client, suite)
            details.update(verify_topic(client, proof))
    with report.stage("backup_restore") as details:
        backup, restored = directory / "backup", directory / "restored"
        counts = backup_library(library / DATABASE_NAME, backup)
        require(
            restore_library(backup, restored) == counts,
            "The restored library counts differ.",
        )
        with workspace(restored, directory / "restored-workspace.log") as client:
            verify_workspace(client)
            for paper in suite.papers.values():
                pdf = call(client, "GET", f"/papers/{paper.paper_id}/pdf").content
                require(
                    sha256(pdf).hexdigest() == paper.paper_id.removeprefix("pdf-"),
                    "A restored PDF differs from its original.",
                )
            details.update(
                **counts,
                **verify_topic(client, proof),
                **verify_reading_position(client, reading_paper, reading_page),
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PaperPilot release acceptance against a new isolated library."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "storage" / "metadata" / "release-acceptance",
    )
    parser.add_argument("--import-timeout", type=float, default=240)
    args = parser.parse_args()
    if not math.isfinite(args.import_timeout) or args.import_timeout <= 0:
        parser.error("--import-timeout must be a positive number of seconds")
    root = args.output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=root))
    report = Report(directory)
    print(f"验收报告 {report.path}", flush=True)
    exit_code = 1
    try:
        verify_release(directory, report, args.import_timeout)
    except (
        AcceptanceError,
        OSError,
        ValueError,
        KeyError,
        httpx.HTTPError,
        KeyboardInterrupt,
    ) as error:
        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        print(str(error) or type(error).__name__, file=sys.stderr)
    else:
        exit_code = 0
        print("发布验收通过", flush=True)
    finally:
        report.data.update(
            status="failed" if exit_code else "pass",
            finished_at=datetime.now(UTC).isoformat(),
        )
        report.write()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
