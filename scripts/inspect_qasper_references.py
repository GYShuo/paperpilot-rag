import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from paper_rag.evaluation.qasper_reference import build_reference_index
from paper_rag.schemas import QAExample

DEMO_PAPER_ID = "1912.01214"
DEMO_QUESTION_ID = "b6f15fb6279b82e34a5bf4828b7b5ddabfdf1d54"


def load_examples(split: str) -> list[QAExample]:
    path = Path(f"data/processed/{split}_qa.jsonl")

    with path.open(encoding="utf-8") as file:
        return [QAExample.model_validate_json(line) for line in file if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect normalized QASPER answer annotations."
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="validation",
    )
    args = parser.parse_args()

    examples = load_examples(args.split)
    index = build_reference_index(examples)

    if not index:
        raise ValueError("No questions found.")

    annotation_types = Counter()
    annotation_distribution = Counter()
    majority_labels = Counter()

    disagreement_count = 0
    ragas_eligible_count = 0

    for item in index.values():
        annotation_distribution[item.annotation_count] += 1

        annotation_types.update(reference.answer_type for reference in item.references)

        majority = item.majority_answerable

        if majority is True:
            majority_labels["answerable"] += 1
        elif majority is False:
            majority_labels["unanswerable"] += 1
        else:
            majority_labels["tie"] += 1

        disagreement_count += int(item.has_answerability_disagreement)
        ragas_eligible_count += int(item.ragas_reference is not None)

    print("========== Reference Statistics ==========")
    print("Split:", args.split)
    print("Questions:", len(index))
    print("Annotations:", sum(annotation_types.values()))
    print(
        "Mean annotations per question:",
        round(mean(item.annotation_count for item in index.values()), 4),
    )

    print("\n========== Annotation Types ==========")

    for name, count in sorted(annotation_types.items()):
        print(f"{name}: {count}")

    print("\n========== Annotations Per Question ==========")

    for number, count in sorted(annotation_distribution.items()):
        print(f"{number} annotations: {count} questions")

    print("\n========== Majority Answerability ==========")

    for label in ("answerable", "unanswerable", "tie"):
        print(f"{label}: {majority_labels[label]}")

    print("Questions with disagreement:", disagreement_count)
    print(
        "Disagreement rate:",
        f"{disagreement_count / len(index):.2%}",
    )
    print(
        "Eligible for reference-based RAGAS metrics:",
        ragas_eligible_count,
    )

    demo = index.get((DEMO_PAPER_ID, DEMO_QUESTION_ID))

    if demo is not None:
        print("\n========== Task 6 Demo References ==========")
        print("Paper ID:", demo.paper_id)
        print("Question ID:", demo.question_id)
        print("Question:", demo.question)
        print("Majority answerable:", demo.majority_answerable)
        print("RAGAS reference:", demo.ragas_reference)

        for number, reference in enumerate(demo.references, start=1):
            print(f"\nReference {number}:")
            print("Type:", reference.answer_type)
            print("Answer:", reference.answer)
            print("Evidence count:", len(reference.evidence))
            print("Text evidence count:", len(reference.text_evidence))


if __name__ == "__main__":
    main()
