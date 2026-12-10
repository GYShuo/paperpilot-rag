import argparse
import json
import math
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from subprocess import CalledProcessError, run
from tempfile import NamedTemporaryFile

import httpx
from fastapi.testclient import TestClient

from paper_rag.api.main import create_app
from paper_rag.data.paper_library import PaperLibrary
from paper_rag.data.storage import storage_paths
from paper_rag.evaluation.pdf_qa_evaluator import (
    Case,
    Suite,
    run_pending_cases,
    summarize,
    validate_references,
)
from paper_rag.generation.config import LLMConfig
from paper_rag.retrieval.config import RetrievalConfig, resolve_embed_model_name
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


def write_checkpoint(
    path: Path,
    metadata: dict,
    cases: list[Case],
    records: dict[str, dict],
    resume_after: datetime | None,
) -> None:
    results = [records[case.id] for case in cases if case.id in records]
    report = {
        **metadata,
        "summary": summarize(results),
        "by_category": {
            category: summarize(
                [item for item in results if item["category"] == category]
            )
            for category in sorted({case.category for case in cases})
        },
        "results": results,
        "pending_case_ids": [case.id for case in cases if case.id not in records],
        "resume_after": resume_after.isoformat() if resume_after else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Chinese QA on PDFs.")
    parser.add_argument(
        "--suite", type=Path, default=SUITE_PATH, help="Use a JSON question suite."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=ROOT / "paper_pdf",
        help="Directory of reference PDFs.",
    )
    parser.add_argument(
        "--report", type=Path, help="Write the evaluation checkpoint here."
    )
    parser.add_argument(
        "--base-url", help="Use a running server instead of the local app."
    )
    parser.add_argument(
        "--case", action="append", help="Evaluate only the given case ID."
    )
    parser.add_argument("--revision", help="Record the revision of the API under test.")
    parser.add_argument("--delay-seconds", type=float, default=0.0)
    parser.add_argument(
        "--resume", action="store_true", help="Continue a matching report."
    )
    args = parser.parse_args()
    if not math.isfinite(args.delay_seconds) or args.delay_seconds < 0:
        parser.error("--delay-seconds must be finite and nonnegative")

    try:
        raw_suite = args.suite.read_bytes()
        suite = Suite.model_validate_json(raw_suite)
        validate_references(suite, args.pdf_dir)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot validate the question suite and PDFs: {exc}")
    suite_digest = sha256(raw_suite).hexdigest()
    if args.report is None:
        args.report = (
            DEFAULT_REPORT
            if args.suite.resolve() == SUITE_PATH
            else (
                DEFAULT_REPORT.with_name(
                    f"{args.suite.stem}.{suite_digest[:10]}.report.json"
                )
            )
        )
    requested = set(args.case or ())
    if requested - {case.id for case in suite.cases}:
        parser.error(
            f"Unknown case IDs: {', '.join(sorted(requested - {case.id for case in suite.cases}))}"
        )
    cases = [case for case in suite.cases if not requested or case.id in requested]

    config = None
    if args.base_url:
        if args.resume and not args.revision:
            parser.error("--resume with --base-url requires --revision")
        client = httpx.Client(base_url=args.base_url, timeout=120)
        target = sha256(args.base_url.encode()).hexdigest()
    else:
        local_config = LLMConfig()
        target = sha256(str(local_config.base_url).encode()).hexdigest()
        config = local_config.model_dump(
            include={
                "model",
                "temperature",
                "max_completion_tokens",
                "reasoning_effort",
                "timeout",
                "max_retries",
            }
        )
        if local_config.api_mode != "openai":
            config["api_mode"] = local_config.api_mode
        client = TestClient(
            create_app(db_path=LIBRARY_DB, process_imports=False),
            raise_server_exceptions=False,
        )

    revision = args.revision
    if revision is None and not args.base_url:
        try:
            revision = run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, CalledProcessError):
            pass
    if args.resume and not revision:
        parser.error("--resume requires a known API revision")

    records: dict[str, dict] = {}
    resume_after = None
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

        retrieval_metadata = None
        if not args.base_url:
            retrieval_cfg = RetrievalConfig()
            retrieval_metadata = {
                "embedding_model": resolve_embed_model_name(
                    retrieval_cfg.embedding_model
                ),
                "embedding_max_seq_length": retrieval_cfg.embedding_max_seq_length,
                "reranker_enabled": retrieval_cfg.reranker_enabled,
                "reranker_model": retrieval_cfg.reranker_model
                if retrieval_cfg.reranker_enabled
                else None,
                "reranker_top_n": retrieval_cfg.reranker_top_n
                if retrieval_cfg.reranker_enabled
                else None,
                "reranker_allow_fallback": retrieval_cfg.reranker_allow_fallback
                if retrieval_cfg.reranker_enabled
                else None,
            }

        metadata = {
            "suite": args.suite.name,
            "suite_sha256": suite_digest,
            "revision": revision,
            "generation": config,
            "target_sha256": target,
            "index_sha256": None if args.base_url else index_fingerprints(needed),
            "case_ids": [case.id for case in cases],
        }
        report_metadata = {**metadata, "retrieval": retrieval_metadata}
        if args.resume:
            try:
                previous = json.loads(args.report.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                parser.error(f"Cannot read checkpoint: {exc}")
            if any(previous.get(key) != value for key, value in metadata.items()):
                parser.error("Checkpoint settings changed. Choose a new report path.")
            if (
                "retrieval" in previous
                and previous.get("retrieval") != retrieval_metadata
            ):
                parser.error("Checkpoint settings changed. Choose a new report path.")
            if previous.get("resume_after"):
                resume_after = datetime.fromisoformat(previous["resume_after"])
                if resume_after > datetime.now(UTC):
                    print(
                        f"Rate limit active until {resume_after.astimezone().isoformat()}."
                    )
                    return 1
            records.update({item["id"]: item for item in previous["results"]})

        completed = {
            case_id
            for case_id, record in records.items()
            if record["outcome"] != "request_error"
        }
        write_checkpoint(args.report, report_metadata, cases, records, None)
        for result, resume_after in run_pending_cases(
            client, cases, suite.papers, completed, args.delay_seconds
        ):
            case_id = result["id"]
            result["attempts"] = records.get(case_id, {}).get("attempts", 0) + 1
            records[case_id] = result
            write_checkpoint(args.report, report_metadata, cases, records, resume_after)
            failed = ", ".join(
                name for name, ok in result.get("checks", {}).items() if not ok
            )
            detail = failed or result.get("error", "")
            print(
                f"{result['outcome']:13} {case_id:30} {result['seconds']:7.2f}s {detail}",
                flush=True,
            )
            if result.get("http_status") == 429:
                if resume_after and resume_after > datetime.now(UTC):
                    print(
                        f"Rate limit active until {resume_after.astimezone().isoformat()}."
                    )
                else:
                    print("Rate limited. Run with --resume when the provider is ready.")

    summary = summarize(list(records.values()))
    print(
        f"{summary['pass']}/{len(cases)} passed. Report: {args.report}",
        flush=True,
    )
    return int(summary["pass"] != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
