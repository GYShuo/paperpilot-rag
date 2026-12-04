import argparse
import json
import math
from hashlib import file_digest, sha256
from pathlib import Path
from time import sleep

import httpx
from fastapi.testclient import TestClient

from paper_rag.api.main import create_app
from paper_rag.data.paper_library import PaperLibrary
from paper_rag.data.storage import storage_paths
from paper_rag.evaluation.pdf_qa_evaluator import (
    Suite,
    run_case,
    summarize,
    validate_references,
)
from paper_rag.generation.config import LLMConfig
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore

ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "data/benchmarks/pdf_qa_zh_v1.json"
DEFAULT_REPORT = ROOT / "storage/metadata/pdf_qa_zh_v1.report.json"
LIBRARY_DB = ROOT / storage_paths().database


def index_fingerprints(needed: set[str]) -> dict[str, dict[str, str]]:
    fingerprints = {}
    for record in PaperLibrary(LIBRARY_DB).list_papers():
        if record.paper_id not in needed:
            continue
        store = WindowedIndexStore(record.index_dir)
        files = (
            store.manifest_path,
            store.chunks_path,
            store.windows_path,
            store.embeddings_path,
        )
        digests = {}
        for path in files:
            with path.open("rb") as item:
                digests[path.name] = file_digest(item, "sha256").hexdigest()
        fingerprints[record.paper_id] = digests
    return fingerprints


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Chinese QA on the bundled PDFs."
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--base-url", help="Use a running server instead of the local app."
    )
    parser.add_argument(
        "--case", action="append", help="Evaluate only the given case ID."
    )
    parser.add_argument("--revision", help="Record the revision of the API under test.")
    parser.add_argument("--delay-seconds", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.delay_seconds) or args.delay_seconds < 0:
        parser.error("--delay-seconds must be finite and nonnegative")

    raw_suite = SUITE_PATH.read_bytes()
    suite = Suite.model_validate_json(raw_suite)
    validate_references(suite, ROOT / "paper_pdf")
    requested = set(args.case or ())
    if requested - {case.id for case in suite.cases}:
        parser.error(
            f"Unknown case IDs: {', '.join(sorted(requested - {case.id for case in suite.cases}))}"
        )
    cases = [case for case in suite.cases if not requested or case.id in requested]

    config = None
    if args.base_url:
        client = httpx.Client(base_url=args.base_url, timeout=120)
    else:
        config = LLMConfig().model_dump(
            include={
                "model",
                "temperature",
                "max_completion_tokens",
                "reasoning_effort",
            }
        )
        client = TestClient(
            create_app(db_path=LIBRARY_DB, process_imports=False),
            raise_server_exceptions=False,
        )

    results = []
    with client:
        response = client.get("/papers")
        response.raise_for_status()
        ready = {
            item["paper_id"] for item in response.json() if item["status"] == "ready"
        }
        needed = {suite.papers[name].paper_id for case in cases for name in case.papers}
        if missing := needed - ready:
            parser.exit(
                2,
                f"Import the selected benchmark PDFs first. Missing: {', '.join(sorted(missing))}\n",
            )

        fingerprints = None if args.base_url else index_fingerprints(needed)
        for index, case in enumerate(cases):
            if index and args.delay_seconds:
                sleep(args.delay_seconds)
            result = run_case(client, case, suite.papers)
            results.append(result)
            failed = ", ".join(
                name for name, ok in result.get("checks", {}).items() if not ok
            )
            detail = failed or result.get("error", "")
            print(
                f"{result['outcome']:13} {case.id:30} {result['seconds']:7.2f}s {detail}",
                flush=True,
            )

    summary = summarize(results)
    report = {
        "suite": SUITE_PATH.name,
        "suite_sha256": sha256(raw_suite).hexdigest(),
        "revision": args.revision,
        "generation": config,
        "index_sha256": fingerprints,
        "summary": summary,
        "by_category": {
            category: summarize(
                [item for item in results if item["category"] == category]
            )
            for category in sorted({case.category for case in cases})
        },
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{summary['pass']}/{summary['total']} passed. Report: {args.report}",
        flush=True,
    )
    return int(summary["pass"] != summary["total"])


if __name__ == "__main__":
    raise SystemExit(main())
