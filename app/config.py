"""
配置模块

负责从环境变量加载应用配置，包括适配器密钥、服务地址、上游 Provider 配置等。
配置通过 lru_cache 缓存，整个应用生命周期内只加载一次。
"""

import os
import re
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from .errors import openai_error


@dataclass(frozen=True)
class ModelConfig:
    """单个模型的配置，包含模型名称和可选的最大像素限制。"""
    name: str
    max_pixels: int | None = None


@dataclass(frozen=True)
class ProviderConfig:
    """上游图像生成服务提供商的配置。"""
    name: str          # 提供商名称标识
    base_url: str      # API 基础 URL（已规范化，以 /v1 结尾）
    api_key: str       # 提供商 API 密钥
    models: dict[str, ModelConfig]  # 支持的模型映射 {模型名: 模型配置}
    timeout: float | None = None    # 提供商级别的请求超时时间（可选）


@dataclass(frozen=True)
class Settings:
    """应用全局配置。"""
    adapter_api_key: str           # 本适配器的访问密钥
    host: str                       # 服务监听地址
    port: int                       # 服务监听端口
    request_timeout_seconds: float  # 默认请求超时时间
    providers: dict[str, ProviderConfig]  # 所有提供商的配置映射


def _normalize_base_url(base_url: str) -> str:
    """
    规范化 base_url，确保以 /v1 结尾。

    Args:
        base_url: 原始 URL 字符串

    Returns:
        规范化后的 URL 字符串
    """
    normalized = base_url.rstrip("/")
    # 如果已经以 /v1 结尾则直接返回，否则追加 /v1
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


# 匹配 PROVIDER_<name>_BASE_URL 格式的环境变量名
_PROVIDER_ENV_RE = re.compile(r"^PROVIDER_(.+)_BASE_URL$")


def _load_providers_from_env() -> dict[str, ProviderConfig]:
    """
    从多行前缀式环境变量加载提供商配置。

    格式示例：
        PROVIDER_providera_BASE_URL=https://api.example.com/v1
        PROVIDER_providera_API_KEY=sk-xxx
        PROVIDER_providera_MODELS=gpt-image-2:1672,fast-image
        PROVIDER_providera_TIMEOUT=30

    MODELS 格式：逗号分隔，每项为 model_name 或 model_name:max_pixels

    Returns:
        提供商名称到配置对象的映射字典

    Raises:
        RuntimeError: 缺少必要字段或格式错误
    """
    # 扫描所有 PROVIDER_<name>_BASE_URL 环境变量，收集 provider 名称
    provider_names: list[str] = []
    for key in os.environ:
        match = _PROVIDER_ENV_RE.match(key)
        if match:
            provider_names.append(match.group(1))

    if not provider_names:
        return {}

    providers: dict[str, ProviderConfig] = {}
    for name in provider_names:
        prefix = f"PROVIDER_{name}_"

        base_url = os.getenv(f"{prefix}BASE_URL", "")
        if not base_url:
            raise RuntimeError(f"Provider {name}: {prefix}BASE_URL is required")

        api_key = os.getenv(f"{prefix}API_KEY", "")
        if not api_key:
            raise RuntimeError(f"Provider {name}: {prefix}API_KEY is required")

        models_str = os.getenv(f"{prefix}MODELS", "")
        if not models_str:
            raise RuntimeError(f"Provider {name}: {prefix}MODELS is required")

        # 解析 MODELS 字符串：逗号分隔，每项为 name 或 name:max_pixels
        model_configs = _parse_models_string(name, models_str)

        timeout_str = os.getenv(f"{prefix}TIMEOUT")
        timeout = float(timeout_str) if timeout_str else None

        providers[name] = ProviderConfig(
            name=name,
            base_url=_normalize_base_url(base_url),
            api_key=api_key,
            models=model_configs,
            timeout=timeout,
        )

    return providers


def _parse_models_string(provider_name: str, models_str: str) -> dict[str, ModelConfig]:
    """
    解析逗号分隔的模型字符串。

    格式：model_name 或 model_name:max_pixels，逗号分隔。
    示例：gpt-image-2:1672,fast-image,dalle3:2048

    Args:
        provider_name: 所属提供商名称（用于错误信息）
        models_str: 模型配置字符串

    Returns:
        模型名称到配置对象的映射字典
    """
    model_configs: dict[str, ModelConfig] = {}
    for item in models_str.split(","):
        item = item.strip()
        if not item:
            continue
        # 按最后一个冒号分割（模型名可能包含冒号，如 provider:model 格式不太可能但保险起见用 rsplit）
        if ":" in item:
            model_name, pixels_str = item.rsplit(":", 1)
            # 如果冒号后面是纯数字则为 max_pixels，否则整体作为模型名
            if pixels_str.isdigit():
                max_pixels = int(pixels_str)
                if max_pixels <= 0:
                    raise RuntimeError(f"Provider {provider_name} model {model_name} max_pixels must be positive")
                model_configs[model_name] = ModelConfig(name=model_name, max_pixels=max_pixels)
            else:
                model_configs[item] = ModelConfig(name=item)
        else:
            model_configs[item] = ModelConfig(name=item)

    if not model_configs:
        raise RuntimeError(f"Provider {provider_name}: MODELS must not be empty")

    return model_configs


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    加载并缓存应用全局配置。

    首次调用时从 .env 文件和环境变量中读取配置，后续调用直接返回缓存结果。

    Returns:
        Settings: 应用全局配置对象

    Raises:
        RuntimeError: 缺少必要的环境变量
    """
    # 加载 .env 文件中的环境变量
    load_dotenv()

    # 验证必需的环境变量
    adapter_api_key = os.getenv("ADAPTER_API_KEY")
    if not adapter_api_key:
        raise RuntimeError("ADAPTER_API_KEY is required")

    # 优先使用前缀式环境变量加载 providers
    providers = _load_providers_from_env()
    if not providers:
        raise RuntimeError("No providers configured. Use PROVIDER_<name>_BASE_URL env vars")

    return Settings(
        adapter_api_key=adapter_api_key,
        host=os.getenv("ADAPTER_HOST", "0.0.0.0"),
        port=int(os.getenv("ADAPTER_PORT", "8080")),
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "120")),
        providers=providers,
    )


def resolve_model(model: str, providers: dict[str, ProviderConfig]) -> tuple[ProviderConfig, ModelConfig]:
    """
    根据 "provider/model" 格式的模型标识符解析出对应的提供商和模型配置。

    Args:
        model: 模型标识符，格式为 "provider_name/model_name"
        providers: 所有已配置的提供商字典

    Returns:
        tuple: (提供商配置, 模型配置)

    Raises:
        HTTPException: 格式错误、提供商不存在或模型未配置
    """
    # 验证格式：必须包含 "/" 分隔符
    if "/" not in model:
        raise openai_error("Model must use provider/model format", param="model", code="invalid_model")

    # 按第一个 "/" 分割为 provider 和 model 两部分
    provider_name, upstream_model = model.split("/", 1)
    if not provider_name or not upstream_model:
        raise openai_error("Model must use provider/model format", param="model", code="invalid_model")

    # 查找提供商配置
    provider = providers.get(provider_name)
    if not provider:
        raise openai_error(f"Unknown provider: {provider_name}", param="model", code="unknown_provider")

    # 查找模型配置
    model_config = provider.models.get(upstream_model)
    if not model_config:
        raise openai_error(
            f"Model {upstream_model} is not configured for provider {provider_name}",
            param="model",
            code="model_not_found",
        )

    return provider, model_config