from pathlib import Path

from paper_rag.evaluation.evidence_metrics import (
    evaluate_evidence,
)
from paper_rag.evaluation.qasper_metrics import (
    score_answer,
    score_answerability,
)
from paper_rag.evaluation.qasper_reference import (
    build_question_references,
)
from paper_rag.schemas import (
    PaperDocument,
    QAExample,
    SentenceTokenChunk,
)

PAPER_ID = "1912.01214"
QUESTION_ID = "b6f15fb6279b82e34a5bf4828b7b5ddabfdf1d54"

PREDICTION = (
    "They compare their approaches with pivoting, "
    "multilingual NMT (MNMT), and a cross\u2011lingual "
    "transfer method that does not use pretraining."
)

CITED_CHUNK_ID = "1912.01214:9:sentence-token:0"

PAPER_PATH = Path("data/processed/validation_papers.jsonl")
QA_PATH = Path("data/processed/validation_qa.jsonl")

CHUNK_PATH = Path("data/indexes/qasper_validation_windowed_v2/chunks.jsonl")


def load_paper() -> PaperDocument:
    with PAPER_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            paper = PaperDocument.model_validate_json(line)

            if paper.paper_id == PAPER_ID:
                return paper

    raise ValueError(f"Paper not found: {PAPER_ID}")


def load_question() -> QAExample:
    with QA_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qa = QAExample.model_validate_json(line)

            if qa.paper_id == PAPER_ID and qa.question_id == QUESTION_ID:
                return qa

    raise ValueError(f"Question not found: {QUESTION_ID}")


def load_cited_chunk() -> SentenceTokenChunk:
    with CHUNK_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            chunk = SentenceTokenChunk.model_validate_json(line)

            if chunk.chunk_id == CITED_CHUNK_ID:
                return chunk

    raise ValueError(f"Chunk not found: {CITED_CHUNK_ID}")


def main() -> None:
    paper = load_paper()
    qa = load_question()
    chunk = load_cited_chunk()

    references = build_question_references(qa)

    print("========== Question ==========")
    print("Paper ID:", paper.paper_id)
    print("Question:", qa.question)

    print("\n========== Prediction ==========")
    print(PREDICTION)

    print("\n========== Reference Answers ==========")

    for index, reference in enumerate(references.references):
        print(f"Reference {index + 1}: {reference.answer}")

    answer = score_answer(
        prediction=PREDICTION,
        references=references,
    )

    evidence = evaluate_evidence(
        paper=paper,
        chunks=[chunk],
        references=references,
    )

    answerability = score_answerability([(references.majority_answerable, True)])

    print("\n========== Answer Metrics ==========")
    print(f"Answer F1: {answer.f1:.4f}")
    print(f"Exact Match: {answer.exact_match:.4f}")
    print("Best reference:", answer.best_reference_index + 1)
    print("Best reference type:", answer.best_reference_type)

    print("\n========== Text Evidence Metrics ==========")
    print(f"Precision: {evidence.text.precision:.4f}")
    print(f"Recall: {evidence.text.recall:.4f}")
    print(f"F1: {evidence.text.f1:.4f}")
    print("Predicted paragraphs:", evidence.text.predicted_count)
    print("Reference paragraphs:", evidence.text.reference_count)
    print("Matched paragraphs:", evidence.text.matched_count)

    print("\n========== Body Evidence Metrics ==========")

    if evidence.body is None:
        print("Not applicable")
    else:
        print(f"Precision: {evidence.body.precision:.4f}")
        print(f"Recall: {evidence.body.recall:.4f}")
        print(f"F1: {evidence.body.f1:.4f}")

    print("Eligible references:", evidence.body_reference_count)
    print(
        "Unmatched text evidence:",
        evidence.unmatched_text_evidence_count,
    )

    print("\n========== Answerability ==========")
    print("Gold answerable:", references.majority_answerable)
    print("Predicted answerable:", True)
    print("Accuracy:", answerability.accuracy)

    print("\n========== Predicted Evidence ==========")

    for index, text in enumerate(
        evidence.predicted_evidence,
        start=1,
    ):
        print(f"\nParagraph {index}:")
        print(text)

    print("\n========== Reference Evidence ==========")

    for index, reference in enumerate(
        references.references,
        start=1,
    ):
        print(f"\nReference {index}:")

        for text in reference.text_evidence:
            print(text)


if __name__ == "__main__":
    main()
