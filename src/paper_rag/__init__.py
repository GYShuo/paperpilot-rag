from argparse import ArgumentParser
from importlib.metadata import version
from os import environ
from pathlib import Path

import uvicorn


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
    args = parser.parse_args()
    if args.data_dir is not None:
        environ["PAPERPILOT_DATA_DIR"] = str(args.data_dir.expanduser().resolve())
    uvicorn.run("paper_rag.api.web:app", host=args.host, port=args.port)
