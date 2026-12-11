import re
from collections.abc import Callable
from functools import partial
from threading import Event
from typing import Any

from paper_rag.generation.answer_parser import ValidatedAnswer, combine_cited_answers
from paper_rag.generation.context_packer import EvidenceBlock, PackedContext
from paper_rag.generation.prompt_builder import requests_table_evidence
from paper_rag.generation.query_translation import contains_han
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.pipeline.study_evidence import measured_results, study_limitations

_RESULTS = re.compile(
    r"实测|实验(?:结果|发现)|主要结果|测(?:出|得)的?(?:效果|结果)|"
    r"\b(?:measured|observed|experimental|study)\s+(?:outcomes?|effects?|results?|findings?)\b",
    re.IGNORECASE,
)
_LIMITS = re.compile(
    r"局限|(?:实验|研究|场地|场景)的?限制|适用(?:范围|边界|限制)|"
    r"(?:未来|后续|补做|补充)(?:的)?(?:工作|验证|研究|评估)|"
    r"\b(?:limitations?|future work|further validation|generali[sz]ability)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"如果|假如|假设|拟用于|外推|\b(?:if|hypothetical)\b", re.IGNORECASE
)
_HUMAN = re.compile(
    r"(?:用户|真人|受试者)(?:实验|试验|研究)|\b(?:user|participant)\s+(?:stud(?:y|ies)|experiments?)\b",
    re.IGNORECASE,
)
_CLAUSE = re.compile(r"[。！？?；;\n，、]+|,\s+|\.\s+")
_GENERAL_RESULTS = re.compile(
    r"(?:请)?(?:分别)?(?:说明|概述|回答|列出|总结)?\s*"
    r"(?:已测出的效果|实测结果|主要结果|实验结果|实验发现)$"
)
_MEASURED_QUERY = "results statistically significant differences between methods"
_SCOPE_QUERY = (
    "discussion limitations future work stated assumptions constraints generalization"
)


def answer_study_scope(
    pipeline: RAGPipeline,
    paper_id: str,
    question: str,
    *,
    on_stage: Callable[[str], None] | None = None,
    on_delta: Callable[[str, bool], None] | None = None,
    on_trace: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Event | None = None,
) -> ValidatedAnswer | None:
    """Answer observed results and study limitations with separately retrieved evidence."""
    if not (_RESULTS.search(question) and _LIMITS.search(question)):
        return None

    clauses = [part.strip() for part in _CLAUSE.split(question) if part.strip()]
    focus = " ".join(
        part
        for part in clauses
        if _RESULTS.search(part)
        and not (_LIMITS.search(part) or _HYPOTHETICAL.search(part))
        and not _GENERAL_RESULTS.fullmatch(part)
    )
    proposal = " ".join(part for part in clauses if _HYPOTHETICAL.search(part))
    human_study = bool(_HUMAN.search(question))
    chinese = contains_han(question)
    if chinese:
        observed = "请引用论文结果小节的一条实测比较，用一句简体中文表达原句中的指标、比较对象及高低方向。"
        limitations = "论文的局限与未来工作部分明确写了哪些相关限制，提出了什么后续验证？请引用原文。"
        if human_study:
            observed += "只使用真人参与者的用户实验；选能看到实际结果的原句。"
        if focus:
            observed += f"请逐项核对这里指定的指标「{focus}」。"
        else:
            observed += "请省略检验统计量。"
        if proposal:
            assumption = "场地假设" if "场地" in proposal else "适用假设"
            limitations = (
                f"论文明确写出的{assumption}是什么？请解释该假设与「{proposal}」的关系，"
                "并引述作者拟做的后续工作。"
            )
        labels = ("实测结果 · ", "局限与后续验证 · ")
    else:
        observed = (
            "Quote one measured comparison from the results and state its metric, groups, "
            "and direction. Cover any explicitly requested metrics."
        )
        limitations = "What limitations and future validation do the authors state? Cite each separately."
        if human_study:
            observed += "Use the user study with human participants."
        if focus:
            observed += f"Requested results: {focus}."
        if proposal:
            limitations += f"Proposed setting: {proposal}."
        labels = ("Observed results · ", "Limitations and future work · ")

    first_result = pipeline.answer(
        paper_id,
        observed,
        cited_claims=True,
        retrieval_question=focus or _MEASURED_QUERY,
        select_evidence=None
        if requests_table_evidence(focus)
        else partial(measured_results, human_study=human_study),
        on_stage=on_stage,
        on_delta=on_delta,
        cancel_event=cancel_event,
    )
    if on_delta is not None:
        on_delta("\n", False)
    second_result = pipeline.answer(
        paper_id,
        limitations,
        cited_claims=True,
        retrieval_question=None if proposal else _SCOPE_QUERY,
        select_evidence=study_limitations,
        on_stage=on_stage,
        on_delta=on_delta,
        cancel_event=cancel_event,
    )
    combined = combine_cited_answers(
        zip(labels, (first_result.answer, second_result.answer), strict=True)
    )
    if on_trace is not None:
        merged_candidates = list(first_result.ranked_results)
        seen_ids = {item.chunk.chunk_id for item in merged_candidates}
        for item in second_result.ranked_results:
            if item.chunk.chunk_id not in seen_ids:
                merged_candidates.append(item)
                seen_ids.add(item.chunk.chunk_id)

        merged_blocks: list[EvidenceBlock] = []
        block_offset = 0
        for result_obj in (first_result, second_result):
            for idx, block in enumerate(
                result_obj.prepared_prompt.packed_context.selected, start=1
            ):
                merged_blocks.append(
                    EvidenceBlock(
                        evidence_id=f"E{block_offset + idx}",
                        retrieval_rank=block.retrieval_rank,
                        score=block.score,
                        chunk=block.chunk,
                        paper_title=block.paper_title,
                    )
                )
            block_offset += len(result_obj.prepared_prompt.packed_context.selected)

        merged_packed = PackedContext(
            selected=tuple(merged_blocks),
            text="",
            token_count=(
                first_result.prepared_prompt.packed_context.token_count
                + second_result.prepared_prompt.packed_context.token_count
            ),
            budget=(
                first_result.prepared_prompt.packed_context.budget
                + second_result.prepared_prompt.packed_context.budget
            ),
            candidate_count=len(merged_candidates),
            oversized_candidates=(
                first_result.prepared_prompt.packed_context.oversized_candidates
                + second_result.prepared_prompt.packed_context.oversized_candidates
            ),
        )

        def _sum_opt(a: int | None, b: int | None) -> int | None:
            if a is None and b is None:
                return None
            return (a or 0) + (b or 0)

        on_trace(
            {
                "mode": "study_scope",
                "translated_query": " ; ".join(
                    q
                    for q in (first_result.retrieval_query, second_result.retrieval_query)
                    if q
                ),
                "candidates": merged_candidates,
                "packed_context": merged_packed,
                "prompt_tokens": _sum_opt(
                    first_result.generation.prompt_tokens,
                    second_result.generation.prompt_tokens,
                ),
                "completion_tokens": _sum_opt(
                    first_result.generation.completion_tokens,
                    second_result.generation.completion_tokens,
                ),
                "total_tokens": _sum_opt(
                    first_result.generation.total_tokens,
                    second_result.generation.total_tokens,
                ),
                "retrieval_seconds": (
                    first_result.retrieval_seconds + second_result.retrieval_seconds
                ),
                "generation_seconds": (
                    first_result.generation_seconds + second_result.generation_seconds
                ),
            }
        )
    return combined
