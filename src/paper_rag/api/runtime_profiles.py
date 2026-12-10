import re
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import ValidationError
from pydantic_settings import PydanticBaseSettingsSource

from paper_rag.api.schemas import ProfileSummary
from paper_rag.generation.config import LLMConfig

RERANKER_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "label": "MiniLM-L-6-v2（轻量快速 · ~90 MB）",
    },
    {
        "id": "BAAI/bge-reranker-base",
        "label": "bge-reranker-base（高精度 · ~1.1 GB）",
    },
)

_IGNORED_SUFFIXES = frozenset({"example", "sample", "bak", "dist", "template"})
_PROFILE_SUFFIX_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_KNOWN_PROFILE_NAMES: dict[str, str] = {
    "groq": "Groq",
    "mlx": "MLX",
    "local": "Local",
    "openai": "OpenAI",
    "deepseek": "DeepSeek",
}
_SANITIZED_CONFIG_ERROR = "配置项缺失或格式无效，请检查对应配置文件。"


class ProfileNotFoundError(FileNotFoundError, LookupError):
    """Raised when a requested runtime profile does not exist."""


class _IsolatedLLMConfig(LLMConfig):
    """Validate LLMConfig solely from an explicit dictionary without reading os.environ."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[LLMConfig],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


def _format_profile_label(suffix: str, filename: str) -> str:
    display = _KNOWN_PROFILE_NAMES.get(suffix.casefold())
    if display is None:
        display = f"{suffix[:1].upper()}{suffix[1:]}"
    return f"{display} ({filename})"


def _classify_connection(config: LLMConfig) -> Literal["loopback", "remote"]:
    host = (config.base_url.host or "").strip("[]")
    try:
        loopback = ip_address(host).is_loopback
    except ValueError:
        loopback = host.rstrip(".").casefold() == "localhost"
    return "loopback" if loopback else "remote"


def discover_profiles(env_dir: Path) -> list[tuple[str, str, Path]]:
    """Discover allowlisted .env* profile files under env_dir."""
    if not env_dir.is_dir():
        return []

    profiles: list[tuple[str, str, Path]] = []
    for entry in env_dir.iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        if name == ".env":
            profiles.append(("default", "默认配置 (.env)", entry))
        elif name.startswith(".env."):
            suffix = name[len(".env.") :]
            if (
                _PROFILE_SUFFIX_RE.fullmatch(suffix)
                and suffix.casefold() not in _IGNORED_SUFFIXES
            ):
                profiles.append((suffix, _format_profile_label(suffix, name), entry))

    profiles.sort(key=lambda item: (item[0] != "default", item[0]))
    return profiles


def _load_profile_from_path(file_path: Path) -> LLMConfig:
    try:
        raw_values = dotenv_values(file_path, encoding="utf-8")
    except (OSError, UnicodeError):
        raise ValueError(_SANITIZED_CONFIG_ERROR) from None

    values: dict[str, Any] = {}
    for key, value in raw_values.items():
        if not key.upper().startswith("LLM_"):
            continue
        field_name = key[4:].lower()
        field_info = LLMConfig.model_fields.get(field_name)
        if field_info is None:
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            if not field_info.is_required():
                continue
            values[field_name] = ""
        else:
            values[field_name] = value

    try:
        validated = _IsolatedLLMConfig.model_validate(values)
    except ValidationError:
        raise ValueError(_SANITIZED_CONFIG_ERROR) from None

    return LLMConfig.model_construct(
        _fields_set=set(validated.model_fields_set),
        **{name: getattr(validated, name) for name in LLMConfig.model_fields},
    )


def load_profile_llm_config(env_dir: Path, profile_id: str) -> LLMConfig:
    """Load and validate an isolated LLMConfig for profile_id without touching os.environ."""
    for discovered_id, _, file_path in discover_profiles(env_dir):
        if discovered_id == profile_id:
            return _load_profile_from_path(file_path)
    raise ProfileNotFoundError("未找到指定的模型配置文件。")


def summarize_profiles(env_dir: Path, active_profile_id: str) -> list[ProfileSummary]:
    """Summarize all discovered profiles without exposing secrets or raw file contents."""
    summaries: list[ProfileSummary] = []
    for profile_id, label, file_path in discover_profiles(env_dir):
        active = profile_id == active_profile_id
        try:
            config = _load_profile_from_path(file_path)
        except ValueError as exc:
            summaries.append(
                ProfileSummary(
                    id=profile_id,
                    label=label,
                    filename=file_path.name,
                    configured=False,
                    active=active,
                    detail=str(exc),
                )
            )
            continue

        summaries.append(
            ProfileSummary(
                id=profile_id,
                label=label,
                filename=file_path.name,
                model=config.model,
                connection=_classify_connection(config),
                api_mode=config.api_mode,
                configured=True,
                active=active,
                detail=None,
            )
        )
    return summaries
