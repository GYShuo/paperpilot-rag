from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

from fastapi import APIRouter, HTTPException, Response

from paper_rag.api.dependencies import AppRuntime, RuntimeDep, model_info
from paper_rag.api.runtime_profiles import (
    RERANKER_PRESETS,
    ProfileNotFoundError,
    summarize_profiles,
)
from paper_rag.api.schemas import (
    HealthzResponse,
    ModelHealthResponse,
    ModelInfo,
    RerankerPreset,
    RetrievalRuntimeInfo,
    RuntimeConfigResponse,
    RuntimeConfigUpdate,
)

router = APIRouter()


def _app_version() -> str:
    try:
        return package_version("paper-rag")
    except PackageNotFoundError:
        return "0.99"


@router.get("/healthz")
def get_healthz(response: Response) -> HealthzResponse:
    response.headers["Cache-Control"] = "no-store"
    return HealthzResponse(status="ok", version=_app_version())


def _unconfigured_health() -> ModelHealthResponse:
    return ModelHealthResponse(
        ready=False,
        status="unconfigured",
        model=None,
        detail="问答模型配置不可用。",
        hint="请检查 .env 中的 LLM_BASE_URL、LLM_API_KEY 与 LLM_MODEL 配置。",
    )


def _probe_health(runtime: AppRuntime) -> ModelHealthResponse:
    try:
        config = runtime.get_llm_config()
    except ValueError:
        runtime.clear_cached_health()
        return _unconfigured_health()

    health = runtime.get_llm_client(config).check_health()
    health_resp = ModelHealthResponse(
        ready=health.ready,
        status=health.status,
        model=model_info(config),
        detail=health.detail,
        hint=health.hint,
    )
    runtime.set_cached_health(config, health_resp)
    return health_resp


def _build_runtime_response(
    runtime: AppRuntime, health: ModelHealthResponse
) -> RuntimeConfigResponse:
    active_id = runtime.active_profile_id
    retrieval_cfg = runtime.get_retrieval_config()
    return RuntimeConfigResponse(
        active_profile_id=active_id,
        profiles=summarize_profiles(runtime.env_dir, active_id),
        health=health,
        retrieval=RetrievalRuntimeInfo(
            embedding_model=retrieval_cfg.embedding_model,
            reranker_enabled=retrieval_cfg.reranker_enabled,
            reranker_model=retrieval_cfg.reranker_model,
            reranker_top_n=retrieval_cfg.reranker_top_n,
            reranker_allow_fallback=retrieval_cfg.reranker_allow_fallback,
            reranker_presets=[RerankerPreset(**preset) for preset in RERANKER_PRESETS],
        ),
    )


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
    return _probe_health(runtime)


@router.get("/model/runtime")
def get_model_runtime(
    response: Response, runtime: RuntimeDep, probe: bool = False
) -> RuntimeConfigResponse:
    response.headers["Cache-Control"] = "no-store"
    if probe:
        health_resp = _probe_health(runtime)
    else:
        try:
            config = runtime.get_llm_config()
        except ValueError:
            runtime.clear_cached_health()
            health_resp = _unconfigured_health()
        else:
            cached = runtime.get_cached_health(config)
            if cached is not None:
                health_resp = cached
            else:
                health_resp = ModelHealthResponse(
                    ready=False,
                    status="unavailable",
                    model=model_info(config),
                    detail="待检测模型连接",
                    hint=None,
                )
    return _build_runtime_response(runtime, health_resp)


@router.put("/model/runtime")
def update_model_runtime(
    payload: RuntimeConfigUpdate, response: Response, runtime: RuntimeDep
) -> RuntimeConfigResponse:
    response.headers["Cache-Control"] = "no-store"
    try:
        runtime.apply_runtime_update(
            profile_id=payload.profile_id,
            reranker_enabled=payload.reranker_enabled,
            reranker_model=payload.reranker_model,
            reranker_top_n=payload.reranker_top_n,
            reranker_allow_fallback=payload.reranker_allow_fallback,
        )
    except (ProfileNotFoundError, LookupError) as exc:
        raise HTTPException(
            status_code=404, detail="未找到指定的模型配置文件。"
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc) or "配置参数无效。"
        ) from exc

    health_resp = _probe_health(runtime)
    return _build_runtime_response(runtime, health_resp)
