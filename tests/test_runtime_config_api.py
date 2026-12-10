from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIStatusError

from paper_rag.api import dependencies as api_deps
from paper_rag.api import main as api_main
from paper_rag.api.main import create_app
from paper_rag.api.runtime_profiles import (
    ProfileNotFoundError,
    discover_profiles,
    load_profile_llm_config,
    summarize_profiles,
)
from paper_rag.generation.config import LLMConfig
from paper_rag.retrieval.config import RetrievalConfig

_ENV_VARS_TO_CLEAR = (
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_MODE",
    "LLM_TEMPERATURE",
    "LLM_MAX_COMPLETION_TOKENS",
    "LLM_REASONING_EFFORT",
    "LLM_TIMEOUT",
    "LLM_MAX_RETRIES",
    "EMBEDDING_MODEL",
    "EMBEDDING_QUERY_PREFIX",
    "EMBEDDING_MAX_SEQ_LENGTH",
    "RERANKER_ENABLED",
    "RERANKER_MODEL",
    "RERANKER_TOP_N",
    "RERANKER_BATCH_SIZE",
    "RERANKER_DEVICE",
    "RERANKER_ALLOW_FALLBACK",
)


@pytest.fixture(autouse=True)
def _isolate_process_env(monkeypatch):
    for name in _ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(name, raising=False)
    isolated_retrieval = RetrievalConfig(_env_file=None)
    monkeypatch.setattr(
        "paper_rag.retrieval.config.RetrievalConfig", lambda: isolated_retrieval
    )
    monkeypatch.setattr(api_main, "RetrievalConfig", lambda: isolated_retrieval)


def _write_env(path: Path, values: dict[str, str]) -> Path:
    lines = [f"{key}={val}" for key, val in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_fake_openai_factory():
    created: list[dict[str, object]] = []

    def factory(**kwargs):
        provider = Mock()
        provider.models.list.return_value = SimpleNamespace(data=[])
        provider.with_options.return_value = provider
        provider.close = Mock()
        provider.chat.completions.create = Mock()
        created.append({"kwargs": kwargs, "client": provider})
        return provider

    return factory, created


def test_discover_profiles_allowlist_and_ordering(tmp_path):
    missing_dir = tmp_path / "does-not-exist"
    assert discover_profiles(missing_dir) == []

    for filename in (
        ".env",
        ".env.groq",
        ".env.mlx",
        ".env.local",
        ".env.custom_1",
        ".env.example",
        ".env.local.example",
        ".env.sample",
        ".env.bak",
        ".env.dist",
        ".env.template",
        ".env.EXAMPLE",
        ".env.Sample",
        ".env.foo.bar",
        ".env.prod.bak",
    ):
        (tmp_path / filename).write_text("", encoding="utf-8")

    (tmp_path / ".env.dir").mkdir()

    discovered = discover_profiles(tmp_path)
    assert [(pid, label, path.name) for pid, label, path in discovered] == [
        ("default", "默认配置 (.env)", ".env"),
        ("custom_1", "Custom_1 (.env.custom_1)", ".env.custom_1"),
        ("groq", "Groq (.env.groq)", ".env.groq"),
        ("local", "Local (.env.local)", ".env.local"),
        ("mlx", "MLX (.env.mlx)", ".env.mlx"),
    ]


def test_profile_parsing_isolated_from_os_environ(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://env-leak.example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-env-leak-token-00000")
    monkeypatch.setenv("LLM_MODEL", "env-leak-model")
    monkeypatch.setenv("LLM_API_MODE", "mlx")
    monkeypatch.setenv("LLM_TEMPERATURE", "1.9")
    monkeypatch.setenv("LLM_MAX_COMPLETION_TOKENS", "4096")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "high")
    monkeypatch.setenv("LLM_TIMEOUT", "99")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")

    _write_env(
        tmp_path / ".env.groq",
        {
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": "sk-groq-isolated-token-11111",
            "LLM_MODEL": "llama-3.3-70b-versatile",
            "LLM_REASONING_EFFORT": "",
        },
    )
    _write_env(
        tmp_path / ".env.broken",
        {
            "LLM_MODEL": "broken-only-model",
        },
    )
    _write_env(
        tmp_path / ".env.badurl",
        {
            "LLM_BASE_URL": "not-a-valid-url",
            "LLM_API_KEY": "sk-badurl-secret-22222",
            "LLM_MODEL": "badurl-model",
        },
    )

    groq_cfg = load_profile_llm_config(tmp_path, "groq")
    assert str(groq_cfg.base_url) == "https://api.groq.com/openai/v1"
    assert groq_cfg.api_key.get_secret_value() == "sk-groq-isolated-token-11111"
    assert groq_cfg.model == "llama-3.3-70b-versatile"
    assert groq_cfg.api_mode == "openai"
    assert groq_cfg.temperature == 0.6
    assert groq_cfg.max_completion_tokens == 1536
    assert groq_cfg.reasoning_effort is None
    assert groq_cfg.timeout == 30.0
    assert groq_cfg.max_retries == 1

    with pytest.raises(ValueError) as broken_exc:
        load_profile_llm_config(tmp_path, "broken")
    assert "sk-env-leak-token-00000" not in str(broken_exc.value)

    with pytest.raises(ValueError) as badurl_exc:
        load_profile_llm_config(tmp_path, "badurl")
    assert "sk-badurl-secret-22222" not in str(badurl_exc.value)
    assert "not-a-valid-url" not in str(badurl_exc.value)

    with pytest.raises(ProfileNotFoundError) as missing_exc:
        load_profile_llm_config(tmp_path, "nonexistent")
    assert isinstance(missing_exc.value, LookupError)

    summaries = {item.id: item for item in summarize_profiles(tmp_path, "groq")}
    assert summaries["groq"].configured is True
    assert summaries["groq"].active is True
    assert summaries["groq"].connection == "remote"
    assert summaries["groq"].api_mode == "openai"
    assert summaries["groq"].model == "llama-3.3-70b-versatile"
    assert summaries["groq"].detail is None

    for invalid_id, leaked_secret in (
        ("broken", "broken-only-model"),
        ("badurl", "sk-badurl-secret-22222"),
    ):
        summary = summaries[invalid_id]
        assert summary.configured is False
        assert summary.active is False
        assert summary.model is None
        assert summary.connection is None
        assert summary.api_mode is None
        assert summary.detail is not None
        assert any("\u4e00" <= ch <= "\u9fff" for ch in summary.detail)
        assert leaked_secret not in summary.detail
        assert "sk-env-leak-token-00000" not in summary.detail


def test_zero_secret_leakage_and_env_files_unmodified(tmp_path, monkeypatch, caplog):
    default_secret = "sk-super-secret-token-12345"
    groq_secret = "sk-groq-secret-token-67890"
    broken_secret = "sk-broken-secret-token-99999"

    _write_env(
        tmp_path / ".env",
        {
            "LLM_BASE_URL": "http://127.0.0.1:8012/v1",
            "LLM_API_KEY": default_secret,
            "LLM_MODEL": "local/qwen-32b",
        },
    )
    _write_env(
        tmp_path / ".env.groq",
        {
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": groq_secret,
            "LLM_MODEL": "llama-3.3-70b-versatile",
        },
    )
    _write_env(
        tmp_path / ".env.broken",
        {
            "LLM_BASE_URL": "invalid-scheme-url",
            "LLM_API_KEY": broken_secret,
            "LLM_MODEL": "broken-model",
        },
    )

    before_snapshot = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.iterdir()
        if path.is_file()
    }

    factory, created_clients = _make_fake_openai_factory()
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", factory)

    test_app = create_app(
        tmp_path / "db" / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=tmp_path,
    )

    responses = []
    with caplog.at_level("DEBUG"), TestClient(test_app) as client:
        responses.append(client.get("/model"))
        responses.append(client.get("/model/health"))
        responses.append(client.get("/model/runtime"))
        responses.append(client.get("/model/runtime", params={"probe": True}))
        responses.append(client.put("/model/runtime", json={"profile_id": "groq"}))
        responses.append(client.get("/model"))

        # Force a 401 probe error on the active groq client
        groq_provider = created_clients[-1]["client"]
        groq_provider.models.list.side_effect = APIStatusError(
            f"invalid api key {groq_secret}",
            response=httpx.Response(
                401,
                request=httpx.Request("GET", "https://api.groq.com/openai/v1/models"),
            ),
            body={"error": {"message": f"bad key {groq_secret}"}},
        )
        responses.append(client.get("/model/health"))
        responses.append(client.put("/model/runtime", json={"profile_id": "broken"}))
        responses.append(
            client.put("/model/runtime", json={"profile_id": "missing-profile"})
        )
        responses.append(client.put("/model/runtime", json={"profile_id": "default"}))

    assert responses[-3].status_code == 422
    assert responses[-2].status_code == 404
    assert responses[-1].status_code == 200

    forbidden_substrings = (
        default_secret,
        groq_secret,
        broken_secret,
        "LLM_API_KEY=",
        "invalid-scheme-url",
    )
    for res in responses:
        for secret in forbidden_substrings:
            assert secret not in res.text
    for secret in forbidden_substrings:
        assert secret not in caplog.text

    after_snapshot = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.iterdir()
        if path.is_file()
    }
    assert after_snapshot == before_snapshot


def test_get_model_runtime_without_env_returns_unconfigured_not_500(tmp_path):
    _write_env(
        tmp_path / ".env.example",
        {
            "LLM_BASE_URL": "http://127.0.0.1:8012/v1",
            "LLM_API_KEY": "sk-example",
            "LLM_MODEL": "example/model",
        },
    )

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=tmp_path,
    )

    with TestClient(test_app) as client:
        assert client.get("/model").status_code == 503

        runtime_res = client.get("/model/runtime")
        assert runtime_res.status_code == 200
        assert runtime_res.headers["cache-control"] == "no-store"
        payload = runtime_res.json()
        assert payload["active_profile_id"] == "default"
        assert payload["profiles"] == []
        assert payload["health"]["ready"] is False
        assert payload["health"]["status"] == "unconfigured"
        assert payload["health"]["model"] is None

        probe_res = client.get("/model/runtime", params={"probe": True})
        assert probe_res.status_code == 200
        assert probe_res.headers["cache-control"] == "no-store"
        assert probe_res.json()["health"]["status"] == "unconfigured"


def test_hot_switch_profile_closes_previous_client_and_probes_health(
    tmp_path, monkeypatch
):
    _write_env(
        tmp_path / ".env",
        {
            "LLM_BASE_URL": "http://127.0.0.1:8012/v1",
            "LLM_API_KEY": "sk-default-secret",
            "LLM_MODEL": "local/qwen-32b",
        },
    )
    _write_env(
        tmp_path / ".env.groq",
        {
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": "sk-groq-secret",
            "LLM_MODEL": "llama-3.3-70b-versatile",
        },
    )

    factory, created_clients = _make_fake_openai_factory()
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", factory)

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=tmp_path,
    )

    with TestClient(test_app) as client:
        unprobed = client.get("/model/runtime")
        assert unprobed.status_code == 200
        assert unprobed.headers["cache-control"] == "no-store"
        assert unprobed.json()["health"] == {
            "ready": False,
            "status": "unavailable",
            "model": {"name": "local/qwen-32b", "connection": "loopback"},
            "detail": "待检测模型连接",
            "hint": None,
        }
        assert created_clients == []

        first_health = client.get("/model/health")
        assert first_health.status_code == 200
        assert first_health.json()["ready"] is True
        assert len(created_clients) == 1
        default_provider = created_clients[0]["client"]
        default_provider.models.list.assert_called_once()
        default_provider.chat.completions.create.assert_not_called()

        cached_runtime = client.get("/model/runtime")
        assert cached_runtime.status_code == 200
        assert cached_runtime.json()["health"]["status"] == "ready"
        assert default_provider.models.list.call_count == 1

        switch_groq = client.put("/model/runtime", json={"profile_id": "groq"})
        assert switch_groq.status_code == 200
        assert switch_groq.headers["cache-control"] == "no-store"
        groq_payload = switch_groq.json()
        assert groq_payload["active_profile_id"] == "groq"
        assert groq_payload["health"] == {
            "ready": True,
            "status": "ready",
            "model": {
                "name": "llama-3.3-70b-versatile",
                "connection": "remote",
            },
            "detail": "模型服务已就绪",
            "hint": None,
        }
        profiles_by_id = {p["id"]: p for p in groq_payload["profiles"]}
        assert profiles_by_id["groq"]["active"] is True
        assert profiles_by_id["default"]["active"] is False

        default_provider.close.assert_called_once()
        assert len(created_clients) == 2
        groq_provider = created_clients[1]["client"]
        assert created_clients[1]["kwargs"]["base_url"] == "https://api.groq.com/openai/v1"
        groq_provider.models.list.assert_called_once()
        groq_provider.chat.completions.create.assert_not_called()

        assert client.get("/model").json() == {
            "name": "llama-3.3-70b-versatile",
            "connection": "remote",
        }
        assert client.get("/model/health").json()["model"] == {
            "name": "llama-3.3-70b-versatile",
            "connection": "remote",
        }

        switch_default = client.put("/model/runtime", json={"profile_id": "default"})
        assert switch_default.status_code == 200
        default_payload = switch_default.json()
        assert default_payload["active_profile_id"] == "default"
        assert default_payload["health"]["model"] == {
            "name": "local/qwen-32b",
            "connection": "loopback",
        }
        groq_provider.close.assert_called_once()
        assert client.get("/model").json() == {
            "name": "local/qwen-32b",
            "connection": "loopback",
        }


def test_switch_to_default_without_env_returns_unconfigured_and_closes_client(
    tmp_path, monkeypatch
):
    _write_env(
        tmp_path / ".env.groq",
        {
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": "sk-groq-only-secret",
            "LLM_MODEL": "llama-3.3-70b-versatile",
        },
    )

    factory, created_clients = _make_fake_openai_factory()
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", factory)

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=tmp_path,
    )

    with TestClient(test_app) as client:
        assert client.put("/model/runtime", json={"profile_id": "groq"}).status_code == 200
        assert len(created_clients) == 1
        groq_provider = created_clients[0]["client"]

        res = client.put("/model/runtime", json={"profile_id": "default"})
        assert res.status_code == 200
        payload = res.json()
        assert payload["active_profile_id"] == "default"
        assert payload["health"]["status"] == "unconfigured"
        assert payload["health"]["ready"] is False
        assert payload["health"]["model"] is None
        groq_provider.close.assert_called_once()
        assert client.get("/model").status_code == 503


def test_runtime_update_errors_are_atomic_and_preserve_state(tmp_path, monkeypatch):
    _write_env(
        tmp_path / ".env",
        {
            "LLM_BASE_URL": "http://127.0.0.1:8012/v1",
            "LLM_API_KEY": "sk-default-secret",
            "LLM_MODEL": "local/qwen-32b",
        },
    )
    _write_env(
        tmp_path / ".env.groq",
        {
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": "sk-groq-secret",
            "LLM_MODEL": "llama-3.3-70b-versatile",
        },
    )
    _write_env(
        tmp_path / ".env.broken",
        {
            "LLM_BASE_URL": "https://api.broken.example/v1",
            "LLM_MODEL": "broken-missing-key",
        },
    )

    factory, created_clients = _make_fake_openai_factory()
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", factory)

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=tmp_path,
    )
    runtime = test_app.state.runtime

    with TestClient(test_app) as client:
        setup_res = client.put(
            "/model/runtime",
            json={"profile_id": "groq", "reranker_top_n": 10},
        )
        assert setup_res.status_code == 200
        groq_provider = created_clients[-1]["client"]

        missing_res = client.put(
            "/model/runtime",
            json={"profile_id": "nonexistent", "reranker_top_n": 99},
        )
        assert missing_res.status_code == 404
        assert runtime.active_profile_id == "groq"
        assert runtime.get_retrieval_config().reranker_top_n == 10
        groq_provider.close.assert_not_called()

        broken_res = client.put(
            "/model/runtime",
            json={
                "profile_id": "broken",
                "reranker_enabled": True,
                "reranker_top_n": 88,
            },
        )
        assert broken_res.status_code == 422
        assert runtime.active_profile_id == "groq"
        assert runtime.get_retrieval_config().reranker_enabled is False
        assert runtime.get_retrieval_config().reranker_top_n == 10
        groq_provider.close.assert_not_called()

        bad_reranker_res = client.put(
            "/model/runtime",
            json={"profile_id": "default", "reranker_model": "   "},
        )
        assert bad_reranker_res.status_code == 422
        assert runtime.active_profile_id == "groq"
        groq_provider.close.assert_not_called()


def test_reranker_hot_switch_updates_retrieval_config_and_invalidates_cache(
    tmp_path, monkeypatch
):
    _write_env(
        tmp_path / ".env",
        {
            "LLM_BASE_URL": "http://127.0.0.1:8012/v1",
            "LLM_API_KEY": "sk-default-secret",
            "LLM_MODEL": "local/qwen-32b",
        },
    )

    factory, _ = _make_fake_openai_factory()
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", factory)

    reranker_calls: list[dict[str, object]] = []

    def fake_reranker_cls(*, model_name: str, device: str | None, batch_size: int):
        instance = SimpleNamespace(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
        )
        reranker_calls.append(
            {
                "model_name": model_name,
                "device": device,
                "batch_size": batch_size,
                "instance": instance,
            }
        )
        return instance

    monkeypatch.setattr(api_deps, "CrossEncoderReranker", fake_reranker_cls)

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=tmp_path,
    )
    runtime = test_app.state.runtime

    with TestClient(test_app) as client:
        res1 = client.put(
            "/model/runtime",
            json={
                "reranker_enabled": True,
                "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "reranker_top_n": 12,
                "reranker_allow_fallback": True,
            },
        )
        assert res1.status_code == 200
        retrieval_json = res1.json()["retrieval"]
        assert retrieval_json["reranker_enabled"] is True
        assert retrieval_json["reranker_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert retrieval_json["reranker_top_n"] == 12
        assert retrieval_json["reranker_allow_fallback"] is True
        assert {preset["id"] for preset in retrieval_json["reranker_presets"]} == {
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "BAAI/bge-reranker-base",
        }

        cfg1 = runtime.get_retrieval_config()
        assert cfg1.reranker_enabled is True
        assert cfg1.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert cfg1.reranker_top_n == 12
        assert cfg1.reranker_allow_fallback is True

        reranker_1, top_n_1, fallback_1 = runtime.get_reranker_settings()
        assert reranker_1 is reranker_calls[0]["instance"]
        assert top_n_1 == 12
        assert fallback_1 is True
        assert runtime._cached_reranker is not None
        assert len(reranker_calls) == 1

        # Changing only top_n preserves cached reranker instance
        res2 = client.put("/model/runtime", json={"reranker_top_n": 30})
        assert res2.status_code == 200
        assert runtime._cached_reranker is not None
        reranker_2, top_n_2, _ = runtime.get_reranker_settings()
        assert reranker_2 is reranker_1
        assert top_n_2 == 30
        assert len(reranker_calls) == 1

        # Changing reranker_model invalidates _cached_reranker
        res3 = client.put(
            "/model/runtime", json={"reranker_model": "BAAI/bge-reranker-base"}
        )
        assert res3.status_code == 200
        assert runtime._cached_reranker is None
        reranker_3, top_n_3, _ = runtime.get_reranker_settings()
        assert reranker_3 is reranker_calls[1]["instance"]
        assert reranker_3.model_name == "BAAI/bge-reranker-base"
        assert top_n_3 == 30
        assert len(reranker_calls) == 2

        # Changing reranker_allow_fallback invalidates _cached_reranker
        res4 = client.put("/model/runtime", json={"reranker_allow_fallback": False})
        assert res4.status_code == 200
        assert runtime._cached_reranker is None
        reranker_4, _, fallback_4 = runtime.get_reranker_settings()
        assert reranker_4 is reranker_calls[2]["instance"]
        assert fallback_4 is False
        assert len(reranker_calls) == 3

        # Disabling reranker invalidates _cached_reranker and disables reranker
        res5 = client.put("/model/runtime", json={"reranker_enabled": False})
        assert res5.status_code == 200
        assert runtime._cached_reranker is None
        reranker_5, top_n_5, fallback_5 = runtime.get_reranker_settings()
        assert reranker_5 is None
        assert top_n_5 == 30
        assert fallback_5 is False


def test_create_app_with_env_dir_compatible_with_llm_config_monkeypatch(
    tmp_path, monkeypatch
):
    env_dir = tmp_path / "envs"
    env_dir.mkdir()
    _write_env(
        env_dir / ".env",
        {
            "LLM_BASE_URL": "http://127.0.0.1:8012/v1",
            "LLM_API_KEY": "sk-env-file",
            "LLM_MODEL": "env-file/default-model",
        },
    )
    _write_env(
        env_dir / ".env.groq",
        {
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": "sk-groq-file",
            "LLM_MODEL": "groq/profile-model",
        },
    )

    test_app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
        env_dir=env_dir,
    )

    patched_cfg = LLMConfig(
        api_key="sk-monkeypatched",
        base_url="http://127.0.0.1:8012/v1",
        model="monkeypatched/fixture-model",
        _env_file=None,
    )
    factory, _ = _make_fake_openai_factory()
    monkeypatch.setattr(api_main, "LLMConfig", lambda: patched_cfg)
    monkeypatch.setattr("paper_rag.generation.llm_client.OpenAI", factory)

    with TestClient(test_app) as client:
        assert client.get("/model").json()["name"] == "monkeypatched/fixture-model"
        assert (
            client.get("/model/runtime").json()["health"]["model"]["name"]
            == "monkeypatched/fixture-model"
        )

        switched = client.put("/model/runtime", json={"profile_id": "groq"})
        assert switched.status_code == 200
        assert client.get("/model").json()["name"] == "groq/profile-model"

        restored = client.put("/model/runtime", json={"profile_id": "default"})
        assert restored.status_code == 200
        assert client.get("/model").json()["name"] == "monkeypatched/fixture-model"

    empty_env_dir = tmp_path / "empty_envs"
    empty_env_dir.mkdir()
    empty_app = create_app(
        tmp_path / "library2.db",
        tmp_path / "indexes2",
        tmp_path / "pdfs2",
        process_imports=False,
        env_dir=empty_env_dir,
    )
    with TestClient(empty_app) as client:
        assert client.get("/model").json()["name"] == "monkeypatched/fixture-model"
