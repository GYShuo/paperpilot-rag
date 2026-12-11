import webbrowser
from argparse import ArgumentParser
from importlib.metadata import version
from os import environ
from pathlib import Path
from threading import Timer

import uvicorn


def _workspace_url(host: str, port: int) -> str:
    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    if ":" in browser_host and not browser_host.startswith("["):
        browser_host = f"[{browser_host}]"
    return f"http://{browser_host}:{port}/workspace"


def main() -> None:
    parser = ArgumentParser(
        prog="paper-rag", description="Start the PaperPilot workspace."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('paper-rag')}"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the PaperPilot workspace in the default browser after startup.",
    )
    args = parser.parse_args()
    if args.data_dir is not None:
        environ["PAPERPILOT_DATA_DIR"] = str(args.data_dir.expanduser().resolve())
    if args.open:
        timer = Timer(0.8, webbrowser.open, args=(_workspace_url(args.host, args.port),))
        timer.daemon = True
        timer.start()
    uvicorn.run("paper_rag.api.web:app", host=args.host, port=args.port)
