import os
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
)
from pydantic import ValidationError

from paper_rag.generation.config import LLMConfig
from paper_rag.generation.llm_client import (
    LLMClient,
    LLMGenerationError,
)


@pytest.fixture(autouse=True)
def isolate_llm_environment(monkeypatch):
    for name in tuple(os.environ):
        if name.upper().startswith("LLM_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def config():
    return LLMConfig(
        _env_file=None,
        api_key="test-api-key",
        base_url="https://api.example.com/v1",
        model="test-model",
        reasoning_effort="low",
    )


@pytest.fixture
def messages():
    return [
        {
            "role": "user",
            "content": "Return a JSON object.",
        }
    ]


@pytest.fixture
def mock_client():
    return Mock()


def make_response(
    content='{"answer": "Test answer"}',
    finish_reason="stop",
    include_usage=True,
):
    usage = (
        SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
        )
        if include_usage
        else None
    )

    return SimpleNamespace(
        model="test-model",
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=usage,
    )


def test_config_loads_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")

    config = LLMConfig(_env_file=None)

    assert config.model == "test-model"
    assert config.api_mode == "openai"
    assert config.reasoning_effort == "low"
    assert config.max_completion_tokens == 1536
    assert config.api_key.get_secret_value() == "test-secret"
    assert "test-secret" not in repr(config)


def test_config_loads_env_file(tmp_path):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "LLM_API_KEY=test-key\n"
        "LLM_BASE_URL=https://api.example.com/v1\n"
        "LLM_MODEL=test-model\n"
        "LLM_TEMPERATURE=0.2\n"
        "EMBEDDING_MODEL=unused-model\n",
        encoding="utf-8",
    )

    config = LLMConfig(_env_file=env_file)

    assert config.model == "test-model"
    assert config.temperature == pytest.approx(0.2)


def test_blank_environment_disables_reasoning_effort(config, monkeypatch):
    monkeypatch.setenv("LLM_REASONING_EFFORT", "  ")

    loaded = LLMConfig(
        _env_file=None,
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
    )

    assert loaded.reasoning_effort is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_key": ""},
        {"api_key": "   "},
        {"base_url": "invalid-url"},
        {"model": ""},
        {"api_mode": "unknown"},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"max_completion_tokens": 0},
        {"reasoning_effort": "invalid"},
        {"timeout": 0},
        {"max_retries": -1},
    ],
)
def test_invalid_configuration(overrides):
    values = {
        "api_key": "test-key",
        "base_url": "https://api.example.com/v1",
        "model": "test-model",
    }

    values.update(overrides)

    with pytest.raises(ValidationError):
        LLMConfig(_env_file=None, **values)


def test_client_initialization(config, monkeypatch):
    constructor = Mock()

    monkeypatch.setattr(
        "paper_rag.generation.llm_client.OpenAI",
        constructor,
    )

    LLMClient(config)

    constructor.assert_called_once_with(
        api_key="test-api-key",
        base_url=str(config.base_url),
        timeout=config.timeout,
        max_retries=config.max_retries,
    )


def test_generate_json(config, mock_client, messages):
    create = mock_client.chat.completions.create
    create.return_value = make_response()

    client = LLMClient(config, client=mock_client)
    result = client.generate_json(messages)

    assert result.data == {"answer": "Test answer"}
    assert result.raw_text == '{"answer": "Test answer"}'
    assert result.model == "test-model"

    assert result.prompt_tokens == 20
    assert result.completion_tokens == 10
    assert result.total_tokens == 30

    assert result.finish_reason == "stop"
    assert result.latency_seconds >= 0

    create.assert_called_once_with(
        model="test-model",
        messages=messages,
        temperature=config.temperature,
        max_completion_tokens=config.max_completion_tokens,
        response_format={"type": "json_object"},
        stream=False,
        reasoning_effort="low",
    )


def test_omits_optional_reasoning_effort(config, mock_client, messages):
    config = config.model_copy(
        update={"reasoning_effort": None},
    )

    create = mock_client.chat.completions.create
    create.return_value = make_response()

    client = LLMClient(config, client=mock_client)
    client.generate_json(messages)

    assert "reasoning_effort" not in create.call_args.kwargs


def test_mlx_uses_prompted_json_and_its_token_limit(config, mock_client, messages):
    config = config.model_copy(update={"api_mode": "mlx"})
    create = mock_client.chat.completions.create
    create.return_value = make_response()

    result = LLMClient(config, client=mock_client).generate_json(messages)

    assert result.data == {"answer": "Test answer"}
    create.assert_called_once_with(
        model=config.model,
        messages=messages,
        temperature=config.temperature,
        stream=False,
        max_tokens=config.max_completion_tokens,
    )


def test_generate_without_usage(config, mock_client, messages):
    create = mock_client.chat.completions.create
    create.return_value = make_response(include_usage=False)

    client = LLMClient(config, client=mock_client)
    result = client.generate_json(messages)

    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.total_tokens is None


def test_rejects_empty_messages(config, mock_client):
    client = LLMClient(config, client=mock_client)

    with pytest.raises(ValueError, match="Messages cannot be empty"):
        client.generate_json([])

    mock_client.chat.completions.create.assert_not_called()


def test_rejects_missing_choices(config, mock_client, messages):
    response = make_response()
    response.choices = []

    mock_client.chat.completions.create.return_value = response

    client = LLMClient(config, client=mock_client)

    with pytest.raises(LLMGenerationError, match="no choices"):
        client.generate_json(messages)


@pytest.mark.parametrize("content", ["", "   ", None])
def test_rejects_empty_content(
    config,
    mock_client,
    messages,
    content,
):
    mock_client.chat.completions.create.return_value = make_response(
        content=content,
    )

    client = LLMClient(config, client=mock_client)

    with pytest.raises(LLMGenerationError, match="empty content"):
        client.generate_json(messages)


def test_rejects_invalid_json(config, mock_client, messages):
    mock_client.chat.completions.create.return_value = make_response(
        content="not valid json",
    )

    client = LLMClient(config, client=mock_client)

    with pytest.raises(LLMGenerationError, match="invalid JSON"):
        client.generate_json(messages)


@pytest.mark.parametrize("content", ["[]", "123", "null", '"text"'])
def test_rejects_non_object_json(
    config,
    mock_client,
    messages,
    content,
):
    mock_client.chat.completions.create.return_value = make_response(
        content=content,
    )

    client = LLMClient(config, client=mock_client)

    with pytest.raises(LLMGenerationError, match="JSON object"):
        client.generate_json(messages)


@pytest.mark.parametrize(
    "finish_reason",
    ["length", "content_filter", "tool_calls"],
)
def test_rejects_incomplete_generation(
    config,
    mock_client,
    messages,
    finish_reason,
):
    mock_client.chat.completions.create.return_value = make_response(
        finish_reason=finish_reason,
    )

    client = LLMClient(config, client=mock_client)

    with pytest.raises(LLMGenerationError, match="finish_reason"):
        client.generate_json(messages)


def test_handles_api_error(config, mock_client, messages):
    mock_client.chat.completions.create.side_effect = APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.example.com/v1/chat/completions",
        ),
    )

    client = LLMClient(config, client=mock_client)

    with pytest.raises(
        LLMGenerationError,
        match="APIConnectionError",
    ):
        client.generate_json(messages)


def test_provider_json_validation_error_means_invalid_model_output(
    config, mock_client, messages
):
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://api.example.com/v1/chat/completions"),
    )
    mock_client.chat.completions.create.side_effect = BadRequestError(
        "JSON generation failed.",
        response=response,
        body={"code": "json_validate_failed"},
    )

    with pytest.raises(LLMGenerationError) as error:
        LLMClient(config, client=mock_client).generate_json(messages)

    assert error.value.code == "model_invalid_response"


def test_close_client(config, mock_client):
    client = LLMClient(config, client=mock_client)

    client.close()

    mock_client.close.assert_called_once()


def test_check_health_ready_with_mock_client_makes_zero_chat_calls(config, mock_client):
    mock_client.models.list.return_value = SimpleNamespace(data=[])
    client = LLMClient(config, client=mock_client)

    health = client.check_health()

    assert health.ready is True
    assert health.status == "ready"
    assert health.detail == "模型服务已就绪"
    assert health.hint is None
    mock_client.with_options.assert_not_called()
    mock_client.models.list.assert_called_once_with()
    mock_client.chat.completions.create.assert_not_called()


def test_check_health_real_openai_uses_with_options_and_zero_tokens():
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path))
        return httpx.Response(200, json={"object": "list", "data": []})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    raw_openai = OpenAI(
        api_key="test-key",
        base_url="http://127.0.0.1:8080/v1",
        http_client=http_client,
        timeout=30.0,
        max_retries=2,
    )
    config = LLMConfig(
        _env_file=None,
        api_key="test-key",
        base_url="http://127.0.0.1:8080/v1",
        model="local-model",
    )
    client = LLMClient(config, client=raw_openai)

    try:
        health = client.check_health()
    finally:
        client.close()

    assert health.ready is True
    assert health.status == "ready"
    assert seen_requests == [("GET", "/v1/models")]


@pytest.mark.parametrize(
    ("base_url", "expected_hint_fragment"),
    [
        ("http://127.0.0.1:8080/v1", "本机启动模型服务"),
        ("http://localhost:11434/v1", "本机启动模型服务"),
        ("https://api.example.com/v1", "远程模型服务地址"),
    ],
)
@pytest.mark.parametrize("error_factory", ["conn", "timeout", "os"])
def test_check_health_connection_and_timeout_errors(
    config, mock_client, base_url, expected_hint_fragment, error_factory
):
    config = config.model_copy(update={"base_url": base_url})
    request = httpx.Request("GET", f"{base_url}/models")
    if error_factory == "conn":
        mock_client.models.list.side_effect = APIConnectionError(request=request)
    elif error_factory == "timeout":
        mock_client.models.list.side_effect = APITimeoutError(request=request)
    else:
        mock_client.models.list.side_effect = OSError("connection refused")

    health = LLMClient(config, client=mock_client).check_health()

    assert health.ready is False
    assert health.status == "unavailable"
    assert health.detail == "模型服务未启动或无法连接"
    assert expected_hint_fragment in (health.hint or "")
    mock_client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize(
    ("status_code", "expected_detail"),
    [
        (401, "鉴权失败"),
        (403, "鉴权失败"),
        (500, "响应异常"),
    ],
)
def test_check_health_status_errors(config, mock_client, status_code, expected_detail):
    request = httpx.Request("GET", "https://api.example.com/v1/models")
    response = httpx.Response(status_code, request=request)
    mock_client.models.list.side_effect = APIStatusError(
        "status error", response=response, body=None
    )

    health = LLMClient(config, client=mock_client).check_health()

    assert health.ready is False
    assert health.status == "unavailable"
    assert expected_detail in health.detail
    assert health.hint is not None
    mock_client.chat.completions.create.assert_not_called()


def test_check_health_with_monkeypatched_openai_factory(config, mock_client, monkeypatch):
    mock_client.models.list.return_value = SimpleNamespace(data=[])
    monkeypatch.setattr(
        "paper_rag.generation.llm_client.OpenAI",
        lambda **_kwargs: mock_client,
    )

    health = LLMClient(config).check_health()

    assert health.ready is True
    assert health.status == "ready"
    mock_client.models.list.assert_called_once_with()
    mock_client.with_options.assert_not_called()
    mock_client.chat.completions.create.assert_not_called()
