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

# 安全限制常量
MAX_REQUEST_BODY_BYTES = 50 * 1024 * 1024  # 请求体最大 50MB
MAX_IMAGE_BYTES = 50 * 1024 * 1024          # 单张图片最大 50MB
MAX_MESSAGES = 100                           # 单次请求最大消息条数
MAX_IMAGES = 10                              # 单次请求最大图片数

# 支持的模型参数选项（通过 /opt1,opt2 后缀指定，未来可扩展）
SUPPORTED_MODEL_OPTIONS = frozenset({"b64_json"})


@dataclass(frozen=True)
class ModelConfig:
    """单个模型的配置，从请求中动态解析。"""
    name: str
    max_pixels: int | None = None
    options: frozenset[str] = frozenset()

    @property
    def convert_url_to_b64(self) -> bool:
        """是否将上游返回的图片 URL 下载并转换为 base64 data URI。"""
        return "b64_json" in self.options


@dataclass(frozen=True)
class ProviderConfig:
    """上游图像生成服务提供商的配置。"""
    name: str          # 提供商名称标识
    base_url: str      # API 基础 URL（已规范化，以 /v1 结尾）
    api_key: str       # 提供商 API 密钥
    timeout: float | None = None  # 提供商级别的请求超时时间（可选）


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
        PROVIDER_providera_TIMEOUT=30

    Returns:
        提供商名称到配置对象的映射字典

    Raises:
        RuntimeError: 缺少必要字段
    """
    # 扫描所有 PROVIDER_<name>_BASE_URL 环境变量，收集 provider 名称
    provider_names: list[str] = []
    for key in os.environ:
        match = _PROVIDER_ENV_RE.match(key)
        if match:
            raw_name = match.group(1)
            # Windows 下 os.environ 会自动将环境变量名转为大写，统一转为小写以与模型路由保持一致
            provider_names.append(raw_name.lower() if os.name == "nt" else raw_name)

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

        timeout_str = os.getenv(f"{prefix}TIMEOUT")
        timeout = float(timeout_str) if timeout_str else None

        providers[name] = ProviderConfig(
            name=name,
            base_url=_normalize_base_url(base_url),
            api_key=api_key,
            timeout=timeout,
        )

    return providers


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

    # 从前缀式环境变量加载 providers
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


def _has_max_pixels_suffix(value: str) -> bool:
    """判断字符串末尾是否带有合法的 :max_pixels 数字后缀。"""
    if ":" not in value:
        return False
    name_part, pixels_str = value.rsplit(":", 1)
    return bool(name_part) and pixels_str.isdigit()


def resolve_model(model: str, providers: dict[str, ProviderConfig]) -> tuple[ProviderConfig, ModelConfig]:
    """
    根据 "provider/model[:max_pixels][/opt1,opt2]" 格式解析提供商和模型配置。

    支持：
    - "providera/gpt-image-2" → max_pixels=None, options=()
    - "providera/gpt-image-2:1920" → max_pixels=1920, options=()
    - "providera/gpt-image-2/b64_json" → max_pixels=None, options=("b64_json",)
    - "providera/gpt-image-2:1920/b64_json" → max_pixels=1920, options=("b64_json",)
    - "providera/org/model:1920/b64_json" → 兼容上游模型名本身包含 "/" 的情况

    Args:
        model: 模型标识符
        providers: 所有已配置的提供商字典

    Returns:
        tuple: (提供商配置, 模型配置)

    Raises:
        HTTPException: 格式错误、提供商不存在或包含不支持的参数选项
    """
    # 验证格式：必须包含 "/" 分隔符
    if not isinstance(model, str) or "/" not in model:
        raise openai_error("Model must use provider/model format", param="model", code="invalid_model")

    # 按第一个 "/" 分割为 provider 和剩余部分
    provider_name, rest = model.split("/", 1)
    if not provider_name or not rest:
        raise openai_error("Model must use provider/model format", param="model", code="invalid_model")

    # 查找提供商配置（Windows 环境变量大小写不敏感，回退按小写匹配）
    provider = providers.get(provider_name)
    if not provider and os.name == "nt":
        provider = providers.get(provider_name.lower())
    if not provider:
        raise openai_error(f"Unknown provider: {provider_name}", param="model", code="unknown_provider")

    # 解析末尾可选的 /opt1,opt2 参数后缀（兼容模型名本身含 "/" 的格式，如 org/model）
    options: frozenset[str] = frozenset()
    model_part = rest
    if "/" in rest:
        head, tail = rest.rsplit("/", 1)
        tokens = [token.strip().lower() for token in tail.split(",")]
        is_option_suffix = (
            _has_max_pixels_suffix(head)
            or "," in tail
            or tail.strip() == ""
            or any(token in SUPPORTED_MODEL_OPTIONS for token in tokens)
        )
        if is_option_suffix:
            if not head:
                raise openai_error("Model must use provider/model format", param="model", code="invalid_model")
            if not tail.strip() or any(not token for token in tokens):
                raise openai_error("Invalid model options", param="model", code="invalid_model_option")
            unsupported = [token for token in tokens if token not in SUPPORTED_MODEL_OPTIONS]
            if unsupported:
                raise openai_error(
                    f"Unsupported model option(s): {', '.join(unsupported)}",
                    param="model",
                    code="invalid_model_option",
                )
            options = frozenset(tokens)
            model_part = head

    # 解析模型名和可选的 :max_pixels 后缀
    max_pixels = None
    model_name = model_part
    if ":" in model_part:
        name_part, pixels_str = model_part.rsplit(":", 1)
        if pixels_str.isdigit():
            if not name_part:
                raise openai_error("Model must use provider/model format", param="model", code="invalid_model")
            model_name = name_part
            max_pixels = int(pixels_str)

    if not model_name:
        raise openai_error("Model must use provider/model format", param="model", code="invalid_model")

    return provider, ModelConfig(name=model_name, max_pixels=max_pixels, options=options)
