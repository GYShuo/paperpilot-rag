import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Literal, Self
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from paper_rag.generation.context_packer import EvidenceBlock, PackedContext


class AnswerValidationError(ValueError):
    """Raised when a generated answer violates the response contract."""


class NumericEvidenceError(AnswerValidationError):
    """Raised when an answer gives a number absent from its cited text."""


_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_])(?<![A-Za-z][_-])"
    r"(?:(?P<dollar_sign>[+-]?)(?P<dollar_prefix>(?:U\.?S\.?)?\$|USD\b)[ \t]*)?"
    r"(?P<number>[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?)"
    r"(?P<suffix>[kK万亿](?![A-Za-z])|%|[ \t]+percent\b)?"
    r"(?P<dollar_suffix>[ \t]*(?:美元|USD\b|(?:U\.?S\.?[ \t]+)?dollars?\b))?",
    re.IGNORECASE,
)
_TABLE_REFERENCE = re.compile(
    r"(?:\btable\s+|表(?:格)?\s*)\d+[A-Za-z]?(?![\d.])", re.IGNORECASE
)


def numeric_values(text: str) -> set[tuple[Decimal, str]]:
    values = set()
    for match in _NUMBER.finditer(normalize("NFKC", text).replace("−", "-")):
        suffix = (match["suffix"] or "").strip().casefold()
        if suffix == "percent":
            suffix = "%"
        if match["dollar_prefix"] or match["dollar_suffix"]:
            suffix += "USD"
        number = (match["dollar_sign"] or "") + match["number"].replace(",", "")
        try:
            value = Decimal(number)
        except InvalidOperation:
            raise NumericEvidenceError(
                "Could not normalize the cited number."
            ) from None
        values.add((value, suffix))
    return values


def _source_numeric_values(
    block: EvidenceBlock, excerpt: str
) -> set[tuple[Decimal, str]]:
    if block.chunk.kind == "table":
        row = block.chunk.text.splitlines()[-1]
        return numeric_values(
            "\n".join(field.partition(": ")[2] for field in row.split(" | ")[1:])
        )
    return numeric_values(excerpt)


def find_source_excerpt(
    source: str, quote: str, *, before: str = "", after: str = ""
) -> str | None:
    """Return the source text for a quote with whitespace already collapsed."""
    if not quote:
        return None
    direct = re.search(before + re.escape(quote) + after, source)
    if direct:
        return direct[0]
    if "- " not in source:
        return None
    # A model may join words split across PDF lines. Keep the source spelling.
    pieces = re.split(r"(?<=[A-Za-z])(?=[a-z])", quote)
    match = re.search(before + r"(?:- )?".join(map(re.escape, pieces)) + after, source)
    return match[0] if match else None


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


class ExcerptPayload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    evidence_id: str = Field(min_length=1)
    quote: str | None = None


class ClaimPayload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1)
    citations: list[ExcerptPayload | str] = Field(min_length=1)


class ClaimsPayload(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    claims: list[ClaimPayload]


@dataclass(frozen=True)
class CitedExcerpt:
    evidence: EvidenceBlock
    quote: str
    precise: bool


@dataclass(frozen=True)
class CitedClaim:
    text: str
    citations: tuple[CitedExcerpt, ...]


CalculationOperation = Literal["difference", "ratio"]


@dataclass(frozen=True)
class CalculationStep:
    operation: CalculationOperation
    expression: str
    value: str
    unit: str
    approximate: bool = False


@dataclass(frozen=True)
class ValidatedAnswer:
    """A validated response with resolved evidence references."""

    answer: str
    answerable: bool
    citations: tuple[EvidenceBlock, ...]
    claims: tuple[CitedClaim, ...] = ()
    missing_paper_ids: tuple[str, ...] = ()
    calculations: tuple[CalculationStep, ...] = ()
    comparison_note: str | None = None

    @property
    def citation_ids(self) -> tuple[str, ...]:
        return tuple(block.evidence_id for block in self.citations)


def combine_cited_answers(
    parts: Iterable[tuple[str, ValidatedAnswer]],
) -> ValidatedAnswer:
    """Join independently validated claims and give their sources consistent IDs."""
    claims: list[CitedClaim] = []
    evidence: dict[str, EvidenceBlock] = {}
    for label, answer in parts:
        if not answer.claims:
            return ValidatedAnswer(
                answer="unanswerable", answerable=False, citations=()
            )
        for index, claim in enumerate(answer.claims):
            excerpts = []
            for excerpt in claim.citations:
                source = excerpt.evidence
                chunk_id = source.chunk.chunk_id
                if chunk_id not in evidence:
                    evidence[chunk_id] = replace(
                        source, evidence_id=f"E{len(evidence) + 1}"
                    )
                excerpts.append(replace(excerpt, evidence=evidence[chunk_id]))
            claims.append(
                CitedClaim((label if index == 0 else "") + claim.text, tuple(excerpts))
            )
    return ValidatedAnswer(
        answer="\n".join(claim.text for claim in claims) or "unanswerable",
        answerable=bool(claims),
        citations=tuple(evidence.values()),
        claims=tuple(claims),
    )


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


def parse_claims(
    data: dict[str, object], packed_context: PackedContext
) -> ValidatedAnswer:
    """Build the public answer from claims with verified source excerpts."""
    if "claims" not in data:
        result = parse_answer(data, packed_context)
        required = numeric_values(_TABLE_REFERENCE.sub("", result.answer))
        sources = set().union(
            *(
                _source_numeric_values(citation, citation.chunk.text)
                for citation in result.citations
            )
        )
        if required - sources:
            raise NumericEvidenceError("Answer number missing from its cited evidence.")
        return result
    try:
        payload = ClaimsPayload.model_validate(data)
    except ValidationError as exc:
        raise AnswerValidationError(f"Invalid claims payload: {exc}") from None

    evidence = packed_context.citation_map
    claims = []
    used = {}
    for claim in payload.claims:
        if claim.text.casefold() == "unanswerable":
            raise AnswerValidationError("An abstention cannot be a claim.")
        claim_ids: set[str] = set()
        excerpts = []
        for citation in claim.citations:
            evidence_id = (
                citation if isinstance(citation, str) else citation.evidence_id
            )
            block = evidence.get(evidence_id)
            if block is None:
                raise AnswerValidationError(f"Unknown evidence ID: {evidence_id!r}")
            if evidence_id in claim_ids:
                raise AnswerValidationError("A claim repeated an evidence ID.")
            claim_ids.add(evidence_id)
            used[evidence_id] = block
            if block.chunk.kind == "table":
                excerpts.append(CitedExcerpt(block, block.chunk.text, precise=True))
                continue
            source = " ".join(block.chunk.text.split())
            quote = (
                ""
                if isinstance(citation, str)
                else " ".join((citation.quote or "").split())
            )
            original = find_source_excerpt(source, quote)
            excerpts.append(
                CitedExcerpt(block, original or source, original is not None)
            )

        missing = numeric_values(_TABLE_REFERENCE.sub("", claim.text))
        for excerpt in excerpts:
            if not missing:
                break
            missing -= _source_numeric_values(excerpt.evidence, excerpt.quote)
        for index, excerpt in enumerate(excerpts):
            if not missing:
                break
            if excerpt.evidence.chunk.kind == "table":
                continue
            source = " ".join(excerpt.evidence.chunk.text.split())
            found = missing & numeric_values(source)
            if found:
                excerpts[index] = replace(excerpt, quote=source, precise=False)
                missing -= found
        if missing:
            raise NumericEvidenceError("Claim number missing from its cited evidence.")
        claims.append(CitedClaim(claim.text, tuple(excerpts)))

    return ValidatedAnswer(
        answer="\n".join(claim.text for claim in claims) or "unanswerable",
        answerable=bool(claims),
        citations=tuple(used.values()),
        claims=tuple(claims),
    )
