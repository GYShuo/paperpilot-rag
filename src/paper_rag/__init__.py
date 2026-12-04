from argparse import ArgumentParser

import uvicorn


def main() -> None:
    parser = ArgumentParser(description="Start the PaperPilot workspace.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("paper_rag.api.web:app", host=args.host, port=args.port)
