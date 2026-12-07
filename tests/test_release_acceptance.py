import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cli_reports_the_installed_version():
    result = subprocess.run(
        [sys.executable, "-c", "from paper_rag import main; main()", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"paper-rag {version('paper-rag')}"


def test_acceptance_reports_configuration_failure_in_a_separate_library(tmp_path):
    original = tmp_path / "original-library"
    original.mkdir()
    sentinel = original / "paper_library.sqlite3"
    sentinel.write_bytes(b"existing library")
    reports = tmp_path / "acceptance"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "accept_release.py"),
            "--output-dir",
            str(reports),
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "PAPERPILOT_DATA_DIR": str(original),
            "LLM_BASE_URL": "invalid-model-url",
        },
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    [report_path] = reports.glob("*/report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["stages"][0]["name"] == "workspace"
    assert report["stages"][0]["status"] == "failed"
    assert "503" in report["stages"][0]["error"]
    assert (report_path.parent / "workspace.log").is_file()
    assert sentinel.read_bytes() == b"existing library"
