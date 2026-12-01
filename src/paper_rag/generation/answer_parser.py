from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from paper_rag.generation.context_packer import EvidenceBlock, PackedContext


class AnswerValidationError(ValueError):
    """Raised when a generated answer violates the response contract."""


class AnswerPayload(BaseModel):
    """Strict JSON response schema for evidence-grounded answers."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    answer: str
    answerable: bool
    citations: list[str]

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if not self.answer.strip():
            raise ValueError("Answer must not be blank.")

        if len(self.citations) != len(set(self.citations)):
            raise ValueError("Duplicate citation IDs are not allowed.")

        if self.answerable:
            if self.answer.strip().casefold() == "unanswerable":
                raise ValueError("An answerable response cannot be unanswerable.")

            if not self.citations:
                raise ValueError("An answerable response requires citations.")
        else:
            if self.answer != "unanswerable":
                raise ValueError("An unanswerable response must use 'unanswerable'.")

            if self.citations:
                raise ValueError("An unanswerable response cannot contain citations.")

        return self


@dataclass(frozen=True)
class ValidatedAnswer:
    """A validated response with resolved evidence references."""

    answer: str
    answerable: bool
    citations: tuple[EvidenceBlock, ...]

    @property
    def citation_ids(self) -> tuple[str, ...]:
        return tuple(block.evidence_id for block in self.citations)


def parse_answer(
    data: dict[str, object],
    packed_context: PackedContext,
) -> ValidatedAnswer:
    """Validate the response schema and resolve its evidence IDs."""
    try:
        payload = AnswerPayload.model_validate(data)
    except ValidationError as exc:
        raise AnswerValidationError(f"Invalid answer payload: {exc}") from None

    citation_map = packed_context.citation_map
    resolved: list[EvidenceBlock] = []

    for evidence_id in payload.citations:
        if evidence_id not in citation_map:
            raise AnswerValidationError(f"Unknown evidence ID: {evidence_id!r}")

        resolved.append(citation_map[evidence_id])

    return ValidatedAnswer(
        answer=payload.answer,
        answerable=payload.answerable,
        citations=tuple(resolved),
    )
