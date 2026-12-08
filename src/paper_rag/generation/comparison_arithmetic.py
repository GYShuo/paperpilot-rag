import re
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from paper_rag.generation.answer_parser import (
    CalculationOperation,
    CalculationStep,
    CitedClaim,
    CitedExcerpt,
    ValidatedAnswer,
    find_source_excerpt,
)
from paper_rag.generation.context_packer import EvidenceBlock, PackedContext
from paper_rag.generation.query_translation import contains_han

_DIFFERENCE = re.compile(
    r"相差|差多少|差了多少|(?:差值|差額|差额)(?:\s*)(?:是|为|為|有|多少)"
    r"|(?:计算|計算|求出|给出|給出|列出|比较|比較)[^。？?]{0,30}(?:差值|差額|差额)"
    r"|\b(?:difference between|how far apart)\b",
    re.IGNORECASE,
)
_RATIO = re.compile(
    r"多少倍|幾倍|几倍|(?:倍数|倍數|比值|两者之比|兩者之比|二者之比)\s*(?:是|为|為|多少)"
    r"|(?:计算|計算|求出|给出|給出|列出|比较|比較)[^。？?]{0,30}(?:倍数|倍數|比值|两者之比|兩者之比|二者之比)"
    r"|(?:差值|差額|差额)\s*(?:和|与|與|及|以及|、)\s*比例|占[^。？?]{1,45}的比例"
    r"|\b(?:how many times|ratio between|ratio of.+?to)\b",
    re.IGNORECASE,
)
_PAPER_RATIO_ORDER = re.compile(
    r"(第[一二]篇)[^。？?]{0,20}?(?:是|相当于|相當於|为|為|占)"
    r"(第[一二]篇)[^。？?]{0,20}?(?:多少倍|几倍|幾倍|比例|比值)"
)
_QUANTITY = re.compile(
    r"(?:(?P<currency>\$|US\$|U\.S\.\$|USD)\s*)?"
    r"(?P<number>[+\-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:e[+\-]?\d{1,2})?)"
    r"\s*(?P<suffix>[^\d\s].*?)?",
    re.IGNORECASE,
)
_UNITS = {
    "usd": ("USD", "美元"),
    "us dollars": ("USD", "美元"),
    "u.s. dollars": ("USD", "美元"),
    "美元": ("USD", "美元"),
    "%": ("%", "%"),
    "percent": ("%", "%"),
    "participants": ("participants", "人"),
    "people": ("participants", "人"),
    "subjects": ("participants", "人"),
    "人": ("participants", "人"),
    "名参与者": ("participants", "人"),
    "seconds": ("s", "秒"),
    "second": ("s", "秒"),
    "s": ("s", "秒"),
    "秒": ("s", "秒"),
    "minutes": ("min", "分钟"),
    "minute": ("min", "分钟"),
    "min": ("min", "分钟"),
    "分钟": ("min", "分钟"),
    "meters": ("m", "米"),
    "metres": ("m", "米"),
    "m": ("m", "米"),
    "米": ("m", "米"),
    "ms": ("ms", "毫秒"),
    "milliseconds": ("ms", "毫秒"),
    "毫秒": ("ms", "毫秒"),
    "cm": ("cm", "厘米"),
    "centimeters": ("cm", "厘米"),
    "毫米": ("mm", "毫米"),
    "mm": ("mm", "毫米"),
    "millimeters": ("mm", "毫米"),
}
_NEARBY_UNIT = re.compile(
    r"\s*("
    + "|".join(map(re.escape, sorted(_UNITS, key=len, reverse=True)))
    + r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_NEARBY_DOLLAR = re.compile(
    r"(?<![A-Za-z0-9_+\-])(?:U\.S\.\$|US\$|USD|\$)\s*$", re.IGNORECASE
)
_VALUE_START = r"(?<![A-Za-z\d_.．+＋\-−－])(?<!\d[,，])"
_VALUE_END = r"(?![A-Za-z\d_]|[.．,，]\d)"
_HEADER_QUALIFIER = re.compile(r"\s*(?:\(([^()]*)\)|\[([^\[\]]*)\])$")


class _OperandPayload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    evidence_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=1200)
    value: str = Field(min_length=1, max_length=120)


class _ArithmeticPayload(BaseModel):
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    metric: str = Field(max_length=160)
    operands: list[_OperandPayload] = Field(max_length=2)


@dataclass(frozen=True)
class _Operand:
    number: Decimal
    unit: tuple[str, str]
    table_position: tuple[str, str] | None
    excerpt: CitedExcerpt
    literal: str


@dataclass(frozen=True)
class TableCell:
    evidence: EvidenceBlock
    column: str
    value: str


def requested_arithmetic(question: str) -> tuple[CalculationOperation, ...]:
    operations: list[CalculationOperation] = []
    if _DIFFERENCE.search(question):
        operations.append("difference")
    if _RATIO.search(question):
        operations.append("ratio")
    return tuple(operations)


def _text(value: str) -> str:
    return " ".join(normalize("NFKC", value).replace("−", "-").split())


def _original_excerpt(source: str, quote: str) -> str | None:
    start = _VALUE_START if re.match(r"[A-Za-z\d.$．＄+＋−－-]", quote) else ""
    if re.match(r"\d", quote):
        start += r"(?<![$＄])"
    end = _VALUE_END if re.search(r"[A-Za-z\d%％]$", quote) else ""
    return find_source_excerpt(source, quote, before=start, after=end)


def _unit_in_quote(
    quote: str, matches: list[re.Match[str]]
) -> tuple[tuple[str, str], str] | None:
    found = {}
    for match in matches:
        prefix = _NEARBY_DOLLAR.search(quote[: match.start()])
        suffix = _NEARBY_UNIT.match(quote, match.end())
        unit = _UNITS[suffix[1].casefold()] if suffix else None
        if prefix:
            if unit not in {None, _UNITS["usd"]}:
                return None
            unit = _UNITS["usd"]
        if unit is None:
            return None
        start = prefix.start() if prefix else match.start()
        end = suffix.end() if suffix else match.end()
        found.setdefault(unit, quote[start:end])
    return next(iter(found.items())) if len(found) == 1 else None


def _resolve_operand(operand: _OperandPayload, block: EvidenceBlock) -> _Operand | None:
    source = " ".join(block.chunk.text.split())
    quote = _original_excerpt(source, " ".join(operand.quote.split()))
    if quote is None:
        return None
    literal = _text(operand.value)
    match = _QUANTITY.fullmatch(literal)
    if match is None or len(match["number"]) > 40:
        return None
    # Avoid accepting 8 from 18, 8.2, or 1,008 as an exact quoted operand.
    normalized_quote = _text(quote)
    occurrences = list(
        re.finditer(
            _VALUE_START + re.escape(literal) + _VALUE_END,
            normalized_quote,
        )
    )
    if not occurrences:
        return None
    suffix = (match["suffix"] or "").casefold()
    unit = _UNITS.get(suffix, ("", ""))
    if suffix and not unit[0]:
        return None
    if match["currency"]:
        if unit[0] not in {"", "USD"}:
            return None
        unit = _UNITS["usd"]

    table_position = None
    display = operand.value
    if block.chunk.kind == "table":
        header, *cells = _text(block.chunk.text.splitlines()[-1]).split(" | ")
        columns = []
        for cell in cells:
            column, _, value = cell.partition(": ")
            if value == literal and f"{column}: {value}" in normalized_quote:
                columns.append(column)
        if len(columns) != 1:
            return None
        table_position = header.casefold(), columns[0].casefold()
        quote = block.chunk.text
    elif not unit[0]:
        resolved_unit = _unit_in_quote(normalized_quote, occurrences)
        if resolved_unit is None:
            return None
        unit, display = resolved_unit

    return _Operand(
        Decimal(match["number"].replace(",", "")),
        unit,
        table_position,
        CitedExcerpt(block, quote, precise=True),
        display,
    )


def _decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def parse_arithmetic(
    data: dict[str, object],
    packed: PackedContext,
    paper_ids: tuple[str, ...],
    operations: tuple[CalculationOperation, ...],
    question: str,
) -> ValidatedAnswer:
    chinese = contains_han(question)
    missing = (
        "缺少两篇论文中可核对的数值。请写明要比较的同一指标和单位。"
        if chinese
        else "Two verified source values are needed. Specify the same measure and unit in both papers."
    )
    failed = ValidatedAnswer("unanswerable", False, (), comparison_note=missing)
    try:
        plan = _ArithmeticPayload.model_validate(data)
    except ValidationError:
        return failed
    if len(plan.operands) != 2 or not plan.metric:
        return failed

    blocks = packed.citation_map
    inputs = []
    for operand in plan.operands:
        block = blocks.get(operand.evidence_id)
        verified = _resolve_operand(operand, block) if block else None
        if verified is None:
            return failed
        inputs.append(verified)
    if "ratio" in operations and (order := _PAPER_RATIO_ORDER.search(question)):
        numerator = paper_ids[0 if order[1] == "第一篇" else 1]
        inputs.sort(
            key=lambda operand: operand.excerpt.evidence.chunk.paper_id != numerator
        )
    left, right = inputs
    excerpts = (left.excerpt, right.excerpt)
    papers = tuple(excerpt.evidence for excerpt in excerpts)
    if {paper.chunk.paper_id for paper in papers} != set(paper_ids):
        return failed
    if left.unit != right.unit or (
        left.table_position is not None
        and right.table_position is not None
        and left.table_position != right.table_position
    ):
        note = (
            "两处原文的单位或表格统计口径不一致。请指定同一指标的两处原文。"
            if chinese
            else "The source units or table definitions differ. Specify matching measurements."
        )
        return ValidatedAnswer("unanswerable", False, (), comparison_note=note)

    return _calculate(left, right, operations, chinese)


def calculate_table_cells(
    cells: tuple[TableCell, TableCell],
    operations: tuple[CalculationOperation, ...],
    question: str,
) -> ValidatedAnswer | None:
    """Verify two already-selected cells against their indexed table rows."""
    if cells[0] == cells[1]:
        return None
    operands = []
    labels = []
    qualifiers = []
    for cell in cells:
        block = cell.evidence
        if block.chunk.kind != "table":
            return None
        operand = _resolve_operand(
            _OperandPayload(
                evidence_id=block.evidence_id,
                quote=f"{cell.column}: {cell.value}",
                value=cell.value,
            ),
            block,
        )
        if operand is None:
            return None
        qualifier = _HEADER_QUALIFIER.search(_text(cell.column))
        suffix = (qualifier[1] or qualifier[2] or "").casefold() if qualifier else ""
        qualifiers.append(suffix)
        if unit := _UNITS.get(suffix):
            if operand.unit[0] and operand.unit != unit:
                return None
            operand = replace(operand, unit=unit)
        operands.append(operand)
        row = block.chunk.text.splitlines()[-1].split(" | ", 1)[0]
        labels.append(f"{row} · {cell.column.rsplit(' / ', 1)[-1]}")
    if operands[0].unit != operands[1].unit:
        return None
    if qualifiers[0] != qualifiers[1] and any(
        qualifier and qualifier not in _UNITS for qualifier in qualifiers
    ):
        return None
    return _calculate(
        *operands, operations, contains_han(question), labels=tuple(labels)
    )


def _calculate(
    left: _Operand,
    right: _Operand,
    operations: tuple[CalculationOperation, ...],
    chinese: bool,
    *,
    labels: tuple[str, ...] | None = None,
) -> ValidatedAnswer:
    inputs = (left, right)
    excerpts = tuple(
        {item.excerpt.evidence.evidence_id: item.excerpt for item in inputs}.values()
    )
    papers = tuple(excerpt.evidence for excerpt in excerpts)
    if labels is None:
        labels = tuple(
            item.excerpt.evidence.paper_title or item.excerpt.evidence.chunk.paper_id
            for item in inputs
        )

    a, b = (_decimal_text(operand.number) for operand in inputs)
    unit = left.unit[1 if chinese else 0]
    steps = []
    sources = [
        "原文数值" if chinese else "Source values",
        *(
            f"{label} · {operand.literal}"
            for label, operand in zip(labels, inputs, strict=True)
        ),
    ]
    messages = []
    note = None
    with localcontext() as context:
        # The operands accept at most 40 characters and two exponent digits.
        context.prec = 256
        if "difference" in operations:
            value = _decimal_text(abs(left.number - right.number))
            if unit == "%":
                unit = "个百分点" if chinese else "percentage points"
            expression = f"|{a} − {b}| = {value}"
            steps.append(CalculationStep("difference", expression, value, unit))
            messages.append(
                f"{'差值' if chinese else 'Absolute difference'} · {expression} {unit}".rstrip()
            )
        if "ratio" in operations:
            if not right.number:
                note = (
                    "后者为 0，倍数无定义。"
                    if chinese
                    else "Division by zero is undefined."
                )
            else:
                ratio = Fraction(left.number) / Fraction(right.number)
                decimal = Decimal(ratio.numerator) / Decimal(ratio.denominator)
                value = format(decimal, ".8g")
                if "." in value and "e" not in value:
                    value = value.rstrip("0").rstrip(".")
                approximate = Fraction(Decimal(value)) != ratio
                symbol = "≈" if approximate else "="
                expression = f"{a} ÷ {b} {symbol} {value}"
                ratio_unit = "倍" if chinese else "times"
                steps.append(
                    CalculationStep("ratio", expression, value, ratio_unit, approximate)
                )
                label = (
                    "倍数（第一项 ÷ 第二项）"
                    if chinese
                    else "Ratio (first value ÷ second)"
                )
                messages.append(f"{label} · {expression} {ratio_unit}")
    if note:
        messages.append(note)
    if not steps:
        return ValidatedAnswer("unanswerable", False, papers, comparison_note=note)
    answer = "\n".join([*messages, "", *sources])
    return ValidatedAnswer(
        answer,
        True,
        papers,
        (CitedClaim(answer, excerpts),),
        calculations=tuple(steps),
    )
