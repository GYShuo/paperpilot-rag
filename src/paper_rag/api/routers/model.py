from fastapi import APIRouter, HTTPException, Response

from paper_rag.api.dependencies import RuntimeDep, model_info
from paper_rag.api.schemas import ModelHealthResponse, ModelInfo

router = APIRouter()


@router.get("/model")
def get_model(response: Response, runtime: RuntimeDep) -> ModelInfo:
    try:
        config = runtime.get_llm_config()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="问答模型配置不可用。") from exc
    response.headers["Cache-Control"] = "no-store"
    return model_info(config)


@router.get("/model/health")
def get_model_health(response: Response, runtime: RuntimeDep) -> ModelHealthResponse:
    response.headers["Cache-Control"] = "no-store"
    try:
        config = runtime.get_llm_config()
    except ValueError:
        return ModelHealthResponse(
            ready=False,
            status="unconfigured",
            model=None,
            detail="问答模型配置不可用。",
            hint="请检查 .env 中的 LLM_BASE_URL、LLM_API_KEY 与 LLM_MODEL 配置。",
        )
    health = runtime.get_llm_client(config).check_health()
    return ModelHealthResponse(
        ready=health.ready,
        status=health.status,
        model=model_info(config),
        detail=health.detail,
        hint=health.hint,
    )
