import argparse
from pathlib import Path

from paper_rag.data.pdf_parser import PaperPDFError, parse_paper_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a paper PDF into one PaperDocument JSONL record."
    )
    parser.add_argument("pdf", type=Path, help="Path to a text-based paper PDF")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    args = parser.parse_args()

    try:
        paper = parse_paper_pdf(args.pdf)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(paper.model_dump_json() + "\n")
    except (OSError, PaperPDFError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Paper: {paper.title}")
    print(f"Paper ID: {paper.paper_id}")
    print(f"Extracted pages: {len(paper.sections)}")

    for section in paper.sections:
        print(f"  {section.section_name}: {len(section.paragraphs)} text blocks")

    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
