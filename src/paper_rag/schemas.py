from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

_PageCoordinate = Annotated[float, Field(ge=0, le=1)]
_PagePoint = tuple[_PageCoordinate, _PageCoordinate]


class PageRegion(BaseModel):
    """Bounds and optional clockwise corners in fractions of the displayed page."""

    left: float = Field(ge=0, lt=1)
    top: float = Field(ge=0, lt=1)
    right: float = Field(gt=0, le=1)
    bottom: float = Field(gt=0, le=1)
    quad: tuple[_PagePoint, _PagePoint, _PagePoint, _PagePoint] | None = None

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("A page region must have positive width and height.")
        if self.quad is not None:
            if any(
                not (self.left <= x <= self.right and self.top <= y <= self.bottom)
                for x, y in self.quad
            ):
                raise ValueError("The corners must be inside the page region.")
            for i, (ax, ay) in enumerate(self.quad):
                bx, by = self.quad[(i + 1) % 4]
                cx, cy = self.quad[(i + 2) % 4]
                if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) <= 0:
                    raise ValueError("The corners must form a clockwise quadrilateral.")
        return self


class PaperParagraph(BaseModel):
    """A paragraph in a research paper."""

    paragraph_index: int
    text: str
    kind: Literal["text", "table"] = "text"
    table_row_region: PageRegion | None = None


class PaperSection(BaseModel):
    """A section containing multiple paragraphs."""

    section_index: int
    section_name: str
    paragraphs: list[PaperParagraph] = Field(default_factory=list)
    ocr: bool = False


class FigureTable(BaseModel):
    """Metadata of a figure or table."""

    item_index: int
    caption: str | None = None
    file: str | None = None


class PaperDocument(BaseModel):
    """Normalized research paper."""

    paper_id: str
    title: str
    abstract: str
    split: str
    sections: list[PaperSection] = Field(default_factory=list)
    figures_and_tables: list[FigureTable] = Field(default_factory=list)
    authors: str = ""
    year: int | None = None
    page_count: int | None = None


class AnswerAnnotation(BaseModel):
    """One annotator's answer to a question."""

    annotation_id: str | None = None
    worker_id: str | None = None

    unanswerable: bool | None = None
    yes_no: bool | None = None

    free_form_answer: str = ""
    extractive_spans: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    highlighted_evidence: list[str] = Field(default_factory=list)


class QAExample(BaseModel):
    """A question and its answer annotations."""

    question_id: str
    paper_id: str
    question: str
    split: str

    answers: list[AnswerAnnotation] = Field(default_factory=list)


class PaperChunk(BaseModel):
    """A retrievable text chunk with source metadata."""

    chunk_id: str
    paper_id: str
    split: str

    section_index: int
    section_name: str
    paragraph_index: int

    start_char: int
    end_char: int

    text: str


class ChunkSpan(BaseModel):
    """Location of source text within a paragraph and chunk."""

    paragraph_index: int

    # Offsets in the original paragraph.
    start_char: int
    end_char: int

    # Offsets in the final chunk.
    chunk_start: int
    chunk_end: int


class SectionChunk(BaseModel):
    """A chunk that may contain multiple paragraphs."""

    chunk_id: str
    paper_id: str
    split: str

    section_index: int
    section_name: str

    text: str
    spans: list[ChunkSpan] = Field(default_factory=list)


class SentenceTokenChunk(BaseModel):
    """A token-budgeted chunk containing complete sentences."""

    chunk_id: str
    paper_id: str
    split: str

    section_index: int
    section_name: str

    text: str
    spans: list[ChunkSpan] = Field(default_factory=list)

    token_count: int
    sentence_count: int
    kind: Literal["text", "table"] = "text"
    table_row_region: PageRegion | None = None
    ocr: bool = False

    # True when this chunk contains one sentence exceeding
    # the normal token budget.
    oversize_sentence: bool = False


class EmbeddingWindow(BaseModel):
    """A token-limited window used for dense embedding.

    Each window maps back to one complete SentenceTokenChunk.
    Character offsets refer to the parent chunk's text.
    Token offsets refer to the parent's untruncated token sequence.
    """

    window_id: str
    parent_chunk_id: str

    paper_id: str
    split: str

    section_index: int
    section_name: str

    window_index: int

    text: str

    # Character offsets in the parent SentenceTokenChunk.
    start_char: int
    end_char: int

    # Token offsets in the parent token sequence.
    # end token index is exclusive.
    token_start: int
    token_end: int

    # Actual model input length, including special tokens.
    token_count: int
