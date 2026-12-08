import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from unicodedata import normalize

from paper_rag.data.pdf_tables import numbered_table_caption_key
from paper_rag.generation.answer_parser import ValidatedAnswer
from paper_rag.generation.comparison_arithmetic import (
    TableCell,
    calculate_table_cells,
    requested_arithmetic,
)
from paper_rag.generation.context_packer import EvidenceBlock
from paper_rag.generation.prompt_builder import numbered_table_references
from paper_rag.generation.query_translation import contains_han
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import SentenceTokenChunk

_SUBTABLE = re.compile(r"(?:子表|\bsub[ -]?table)\s*(\d+)", re.IGNORECASE)
_CATEGORY = re.compile(
    r"methods?|models?|systems?|algorithms?|datasets?|conditions?|groups?|splits?|"
    r"categor(?:y|ies)|types?|tasks?|classes|labels?|inputs?|方法|模型|算法|数据集|条件|组别|类型|任务|类别|输入"
)
_STATISTIC = re.compile(r"result|statistic|summary|结果|统计量")
_STATISTIC_NAME = re.compile(
    r"m|mean|average|avg|median|sd|std|standard deviation|se|sem|standard error|均值|平均值|中位数|标准差|标准误"
)
_DIRECTION = re.compile(r"相当于|相當於|除以|是|为|為|占|比|\b(?:is|divided by|to)\b")
_REFERENCE_ORDER = re.compile(r"(前者|后者|後者)[^。！？?]{0,24}?(前者|后者|後者)")
_BASELINE = re.compile(
    r"基准|基準|分母|分子|\b(?:numerator|denominator|as a baseline)\b"
)
_COLUMN_QUALIFIER = re.compile(r"\s*(?:\([^()]*\)|\[[^\[\]]*\])$")


@dataclass(frozen=True)
class _Row:
    chunk: SentenceTokenChunk
    table: tuple[str, str]
    heading: str
    name: str
    cells: dict[str, str]

    def aliases(self) -> tuple[str, ...]:
        if _STATISTIC.fullmatch(_key(self.heading)):
            if _key(self.name) in {"m", "mean", "average"}:
                return self.name, "平均", "均值", "mean", "average"
            if _key(self.name) in {"sd", "std", "standard deviation"}:
                return self.name, "标准差", "standard deviation"
        return (self.name,)


def _key(text: str) -> str:
    text = " ".join(normalize("NFKC", text).casefold().split())
    return re.sub(r"\s*([+/])\s*", r"\1", text)


def _mentions(question: str, names: tuple[str, ...]) -> list[re.Match[str]]:
    matches = []
    for name in names:
        if not (label := _key(name)):
            continue
        left = r"(?<![a-z0-9_])" if re.match(r"[a-z0-9_]", label) else ""
        right = r"(?![a-z0-9_])" if re.search(r"[a-z0-9_]$", label) else ""
        matches.extend(
            re.finditer(
                r"(?<![/+])" + left + re.escape(label) + right + r"(?![/+]|\s*[\[(])",
                question,
            )
        )
    return matches


def _label_hits(
    question: str, aliases: Iterable[tuple[str, ...]]
) -> tuple[list[re.Match[str]], ...]:
    groups = [_mentions(question, names) for names in aliases]
    longest: dict[int, int] = {}
    for hits in groups:
        for hit in hits:
            longest[hit.start()] = max(longest.get(hit.start(), 0), hit.end())
    return tuple(
        [hit for hit in hits if hit.end() == longest[hit.start()]] for hits in groups
    )


def _read_rows(
    chunks: list[SentenceTokenChunk], table: tuple[bool, str], subtable: str
) -> list[_Row]:
    rows = []
    for chunk in chunks:
        lines = chunk.text.splitlines()
        if (
            chunk.kind != "table"
            or len(lines) < 2
            or numbered_table_caption_key(lines[0]) != table
        ):
            continue
        panel = (
            lines[1].removeprefix("Subtable ")
            if lines[1].startswith("Subtable ")
            else ""
        )
        if subtable and subtable != panel:
            continue
        fields = lines[-1].split(" | ")
        heading, separator, name = fields[0].partition(": ")
        if not (separator and name):
            continue
        cells: dict[str, str] = {}
        for field in fields[1:]:
            column, separator, value = field.partition(": ")
            if not separator or column in cells:
                break
            cells[column] = value
        else:
            if cells:
                rows.append(_Row(chunk, (lines[0], panel), heading, name, cells))
    return rows


def _column_mentions(rows: list[_Row], question: str) -> dict[str, tuple[str, ...]]:
    leaves = {
        column: _COLUMN_QUALIFIER.sub("", column.rsplit(" / ", 1)[-1])
        for row in rows
        for column in row.cells
    }
    counts = Counter(map(_key, leaves.values()))
    aliases_by_column = {
        column: (column, leaf) if counts[_key(leaf)] == 1 else (column,)
        for column, leaf in leaves.items()
    }
    return {
        column: aliases
        for (column, aliases), hits in zip(
            aliases_by_column.items(),
            _label_hits(question, aliases_by_column.values()),
            strict=True,
        )
        if hits
    }


def _matching_columns(left: str, right: str) -> bool:
    left_group, _, left_label = left.rpartition(" / ")
    right_group, _, right_label = right.rpartition(" / ")
    names = tuple(
        _key(_COLUMN_QUALIFIER.sub("", label)) for label in (left_label, right_label)
    )
    if names[0] != names[1] and all(_STATISTIC_NAME.fullmatch(name) for name in names):
        return False
    return _key(left_group) == _key(right_group) or names[0] == names[1]


def _ratio_order(
    question: str, aliases: tuple[tuple[str, ...], tuple[str, ...]]
) -> tuple[int, int] | None:
    first = tuple(
        min(hit.start() for hit in hits) for hits in _label_hits(question, aliases)
    )
    default = (0, 1) if first[0] < first[1] else (1, 0)
    if "ratio" not in requested_arithmetic(question):
        return default
    orders = set()
    for clause in re.split(r"[。！？?;；]|,(?!\d)", question):
        if "ratio" not in requested_arithmetic(clause):
            continue
        if reference := _REFERENCE_ORDER.search(clause):
            if reference[1] != reference[2]:
                orders.add(default if reference[1] == "前者" else default[::-1])
            continue
        hits_by_label = _label_hits(clause, aliases)
        mentioned = sum(bool(hits) for hits in hits_by_label)
        if mentioned == 1 and _DIRECTION.search(clause):
            return None
        for connector in _DIRECTION.finditer(clause):
            left = [
                index
                for index, hits in enumerate(hits_by_label)
                if any(hit.end() <= connector.start() for hit in hits)
            ]
            right = [
                index
                for index, hits in enumerate(hits_by_label)
                if any(hit.start() >= connector.end() for hit in hits)
            ]
            if len(left) == len(right) == 1 and left != right:
                orders.add((left[0], right[0]))
    if len(orders) == 1:
        return orders.pop()
    if orders or _BASELINE.search(question):
        return None
    return default


def answer_table_arithmetic(
    store: WindowedIndexStore, paper_id: str, question: str
) -> ValidatedAnswer | None:
    """Calculate from two unambiguous indexed cells in a named table."""
    operations = requested_arithmetic(question)
    tables = numbered_table_references(question)
    if not operations or not tables:
        return None
    chinese = contains_han(question)
    note = (
        "缺少可核对的两个单元格。请写明同一表中的行名和两列名，或一列名和两行名。"
        if chinese
        else "Specify two comparable cells in one table by their row and column labels."
    )
    failed = ValidatedAnswer("unanswerable", False, (), comparison_note=note)
    if len(tables) != 1:
        return failed
    normalized = _key(question)
    panels = set(_SUBTABLE.findall(normalized))
    if len(panels) > 1:
        return failed
    chunks, _, _, _ = store.load(show_progress_bar=False)
    if any(chunk.paper_id != paper_id for chunk in chunks):
        raise ValueError("Index and paper ID do not match.")
    rows = _read_rows(chunks, tables.pop(), next(iter(panels), ""))
    columns = _column_mentions(rows, normalized)
    named_rows = [
        row
        for row, hits in zip(
            rows, _label_hits(normalized, (row.aliases() for row in rows)), strict=True
        )
        if hits
    ]

    if len(columns) == 2 and len(named_rows) <= 1:
        matching = [
            row for row in (named_rows or rows) if columns.keys() <= row.cells.keys()
        ]
        if len(matching) != 1:
            return failed
        left, right = columns
        if not _matching_columns(left, right):
            return failed
        a = b = matching[0]
        aliases = (columns[left], columns[right])
    elif len(columns) == 1 and len(named_rows) == 2:
        a, b = named_rows
        left = right = next(iter(columns))
        if (
            a.table != b.table
            or _key(a.heading) != _key(b.heading)
            or not _CATEGORY.fullmatch(_key(a.heading))
        ):
            return failed
        if left not in a.cells or right not in b.cells or _key(a.name) == _key(b.name):
            return failed
        aliases = (a.aliases(), b.aliases())
    else:
        return failed

    order = _ratio_order(normalized, aliases)
    if order is None:
        return failed
    blocks: dict[str, EvidenceBlock] = {}
    cells = []
    selected = ((a, left), (b, right))
    for index in order:
        row, column = selected[index]
        block = blocks.get(row.chunk.chunk_id)
        if block is None:
            rank = len(blocks) + 1
            block = EvidenceBlock(f"E{rank}", rank, 0.0, row.chunk)
            blocks[row.chunk.chunk_id] = block
        cells.append(TableCell(block, column, row.cells[column]))
    result = calculate_table_cells((cells[0], cells[1]), operations, question)
    if result is not None:
        return result
    note = (
        "两处单元格的单位或数值格式无法对齐。请核对表头和数值。"
        if chinese
        else "The two values cannot be verified in compatible units."
    )
    return ValidatedAnswer("unanswerable", False, (), comparison_note=note)
