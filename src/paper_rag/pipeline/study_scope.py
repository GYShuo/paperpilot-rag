import re
from dataclasses import replace
from functools import partial

from paper_rag.generation.answer_parser import CitedClaim, ValidatedAnswer
from paper_rag.generation.context_packer import EvidenceBlock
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
    pipeline: RAGPipeline, paper_id: str, question: str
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

    observations = pipeline.answer(
        paper_id,
        observed,
        cited_claims=True,
        retrieval_question=focus or _MEASURED_QUERY,
        select_evidence=None
        if requests_table_evidence(focus)
        else partial(measured_results, human_study=human_study),
    ).answer
    boundaries = pipeline.answer(
        paper_id,
        limitations,
        cited_claims=True,
        retrieval_question=None if proposal else _SCOPE_QUERY,
        select_evidence=study_limitations,
    ).answer
    if not observations.claims or not boundaries.claims:
        return ValidatedAnswer(answer="unanswerable", answerable=False, citations=())

    claims: list[CitedClaim] = []
    evidence: dict[str, EvidenceBlock] = {}
    for label, answer in zip(labels, (observations, boundaries), strict=True):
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
        answer="\n".join(claim.text for claim in claims),
        answerable=True,
        citations=tuple(evidence.values()),
        claims=tuple(claims),
    )
