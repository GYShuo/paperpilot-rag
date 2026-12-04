import argparse
from pathlib import Path

from paper_rag.data.library_snapshot import backup_library, restore_library
from paper_rag.data.storage import storage_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Back up or restore a PaperPilot library."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    backup = commands.add_parser("backup")
    backup.add_argument("destination", type=Path)
    backup.add_argument("--db", type=Path, default=storage_paths().database)
    restore = commands.add_parser("restore")
    restore.add_argument("backup", type=Path)
    restore.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "backup":
        result = backup_library(args.db, args.destination)
    else:
        result = restore_library(args.backup, args.destination)
    print(
        f"{args.destination}: {result['papers']} papers, {result['indexes']} indexes, "
        f"{result['jobs']} import jobs"
    )


if __name__ == "__main__":
    main()
