import re
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi import Path as PathParam

from paper_rag.api.dependencies import (
    AppRuntime,
    RuntimeDep,
    citation_fingerprint,
    citation_label,
    citation_location,
    markdown_attachment,
    markdown_quote,
    markdown_title,
    paper_response,
    topic_evidence_response,
)
from paper_rag.api.routers.notebooks import notebook_markdown
from paper_rag.api.schemas import (
    TOPIC_EVIDENCE_MARKER,
    CitationResponse,
    TopicCreate,
    TopicEdit,
    TopicEvidenceResponse,
    TopicID,
    TopicPapers,
    TopicResponse,
    TopicSearchHit,
    TopicSearchPage,
)
from paper_rag.data.paper_library import PaperRecord
from paper_rag.data.research_topics import ResearchTopic, TopicListItem

router = APIRouter()


def topic_sources(
    runtime: AppRuntime, topic_id: int
) -> tuple[ResearchTopic, list[PaperRecord]]:
    stored = runtime.topics.get(topic_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="找不到这个研究专题。")
    topic, paper_ids = stored
    papers = sorted(
        runtime.get_papers(paper_ids), key=lambda paper: paper.title.casefold()
    )
    return topic, papers


def topic_response(
    runtime: AppRuntime, topic: ResearchTopic, papers: list[PaperRecord]
) -> TopicResponse:
    return TopicResponse(
        id=topic.id,
        title=topic.title,
        text=topic.text,
        version=topic.version,
        papers=[paper_response(paper) for paper in papers],
        evidence=[
            topic_evidence_response(item)
            for item in runtime.topics.list_evidence(topic.id)
        ],
    )


@router.get("/topics")
def list_topics(response: Response, runtime: RuntimeDep) -> list[TopicListItem]:
    response.headers["Cache-Control"] = "no-store"
    return runtime.topics.list_topics()


@router.post("/topics", status_code=201)
def create_topic(payload: TopicCreate, runtime: RuntimeDep) -> TopicResponse:
    return topic_response(runtime, runtime.topics.create(payload.title), [])


@router.get("/topics/{topic_id}.md")
def export_topic(
    topic_id: TopicID, request: Request, runtime: RuntimeDep
) -> Response:
    topic, papers = topic_sources(runtime, topic_id)
    evidence = {
        str(item.number): topic_evidence_response(item)
        for item in runtime.topics.list_evidence(topic_id)
    }
    cited: dict[str, TopicEvidenceResponse] = {}

    def insert_source(match: re.Match[str]) -> str:
        number = match[1]
        source = evidence.get(number)
        if source is None:
            return match[0]
        cited[number] = source
        return f"[证据 {number}](<{citation_location(request, source.citation)}>)"

    sections = [
        f"# {markdown_title(topic.title)}",
        "## 研究小结",
        TOPIC_EVIDENCE_MARKER.sub(insert_source, topic.text) or "暂无小结。",
    ]
    if cited:
        sections.append("### 小结证据")
    for number, source in cited.items():
        citation = source.citation
        sections.extend(
            [
                f"**证据 {number}** · {markdown_title(citation.paper_title)}",
                f"[{citation_label(citation)}](<{citation_location(request, citation)}>)",
                markdown_quote(citation.text),
                f"来源问题\n\n{markdown_quote(source.question)}",
            ]
        )
    for paper in papers:
        sections.extend(notebook_markdown(runtime, paper, request, "##"))
    return markdown_attachment(sections, f"paperpilot-topic-{topic_id}.md")


@router.get("/topics/{topic_id}")
def read_topic(
    topic_id: TopicID, response: Response, runtime: RuntimeDep
) -> TopicResponse:
    response.headers["Cache-Control"] = "no-store"
    return topic_response(runtime, *topic_sources(runtime, topic_id))


@router.get("/topics/{topic_id}/search")
def search_topic(
    topic_id: TopicID,
    response: Response,
    runtime: RuntimeDep,
    q: Annotated[str, Query(min_length=1, max_length=120)],
    limit: Annotated[int, Query(ge=1, le=40)] = 16,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
) -> TopicSearchPage:
    topic_sources(runtime, topic_id)
    response.headers["Cache-Control"] = "no-store"
    matches = runtime.topics.search(topic_id, q, limit=limit + 1, offset=offset)
    hits = []
    for match in matches[:limit]:
        citation = (
            CitationResponse.model_validate_json(match.citation_json)
            if match.citation_json
            else None
        )
        hits.append(
            TopicSearchHit(
                kind=match.kind,
                paper_id=match.paper_id,
                title=match.title,
                snippet=match.snippet,
                matched_question=match.matched_question,
                number=match.number,
                page_number=citation.page_number if citation else None,
                location_url=citation.location_url if citation else None,
            )
        )
    return TopicSearchPage(
        results=hits,
        next_offset=offset + limit if len(matches) > limit else None,
    )


@router.put("/topics/{topic_id}")
def update_topic(
    topic_id: TopicID, payload: TopicEdit, runtime: RuntimeDep
) -> ResearchTopic:
    result = runtime.topics.update(topic_id, payload.title, payload.text, payload.version)
    if result is None:
        topic_sources(runtime, topic_id)
        raise HTTPException(status_code=409, detail="专题已在别处更新。")
    return result


@router.post("/topics/{topic_id}/evidence/{bookmark_id}")
def attach_topic_evidence(
    topic_id: TopicID,
    bookmark_id: Annotated[int, PathParam(gt=0, le=2**63 - 1)],
    runtime: RuntimeDep,
) -> TopicEvidenceResponse:
    bookmark = runtime.notes.get_bookmark(bookmark_id)
    if bookmark is None:
        raise HTTPException(status_code=404, detail="找不到这条收藏引用。")
    citation = CitationResponse.model_validate_json(bookmark.citation_json)
    source = runtime.topics.capture_evidence(
        topic_id,
        citation.paper_id,
        citation_fingerprint(citation),
        question=bookmark.question,
        citation_json=bookmark.citation_json,
    )
    if source is None:
        topic_sources(runtime, topic_id)
        raise HTTPException(
            status_code=409, detail="请先把证据所在的论文加入当前专题。"
        )
    return topic_evidence_response(source)


@router.put("/topics/{topic_id}/papers")
def add_topic_papers(
    topic_id: TopicID, payload: TopicPapers, runtime: RuntimeDep
) -> TopicResponse:
    runtime.get_papers(payload.paper_ids)
    if not runtime.topics.add_papers(topic_id, payload.paper_ids):
        raise HTTPException(status_code=404, detail="找不到这个研究专题。")
    return topic_response(runtime, *topic_sources(runtime, topic_id))


@router.delete("/topics/{topic_id}/papers/{paper_id}", status_code=204)
def remove_topic_paper(topic_id: TopicID, paper_id: str, runtime: RuntimeDep) -> None:
    topic_sources(runtime, topic_id)
    runtime.topics.remove_paper(topic_id, paper_id)


@router.delete("/topics/{topic_id}", status_code=204)
def delete_topic(topic_id: TopicID, runtime: RuntimeDep) -> None:
    if not runtime.topics.delete(topic_id):
        raise HTTPException(status_code=404, detail="找不到这个研究专题。")
