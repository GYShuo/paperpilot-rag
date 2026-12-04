import argparse
import sqlite3
from pathlib import Path

from paper_rag.data.paper_library import PaperLibrary, PaperRecord
from paper_rag.data.storage import storage_paths
from paper_rag.schemas import PaperDocument

DEFAULT_DATABASE_PATH = storage_paths().database
DEFAULT_INDEX_ROOT = storage_paths().indexes


def print_paper(paper: PaperRecord) -> None:
    print(f"[{paper.status}] {paper.title}")
    print(f"  Paper ID: {paper.paper_id}")
    print(f"  PDF: {paper.pdf_path}")
    print(f"  Index: {paper.index_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the local paper library.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE_PATH)
    commands = parser.add_subparsers(dest="command", required=True)

    import_command = commands.add_parser("import", help="Import and index a PDF.")
    import_command.add_argument("--pdf", type=Path, required=True)
    import_command.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    import_command.add_argument("--batch-size", type=int, default=4)
    import_command.add_argument("--device", default="cpu")

    register = commands.add_parser("register", help="Register a completed V2 index.")
    register.add_argument("--paper-jsonl", type=Path, required=True)
    register.add_argument("--pdf", type=Path, required=True)
    register.add_argument("--index-dir", type=Path, required=True)
    commands.add_parser("list", help="List registered papers.")

    args = parser.parse_args()
    library = PaperLibrary(args.db)

    try:
        if args.command == "import":
            from paper_rag.pipeline.paper_importer import import_paper_pdf

            record, reused = import_paper_pdf(
                pdf_path=args.pdf,
                library=library,
                index_root=args.index_root,
                device=args.device,
                batch_size=args.batch_size,
            )
            print("Reused existing index." if reused else "Built a new index.")
            print_paper(record)
            return

        if args.command == "register":
            paper = PaperDocument.model_validate_json(args.paper_jsonl.read_bytes())
            record = library.register_indexed_paper(
                paper=paper,
                pdf_path=args.pdf,
                index_dir=args.index_dir,
            )
            print_paper(record)
            return

        papers = library.list_papers()
    except (
        OSError,
        EOFError,
        RuntimeError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if not papers:
        print("No papers registered.")
        return

    for paper in papers:
        print_paper(paper)


if __name__ == "__main__":
    main()
