"""
认证模块

提供 FastAPI 依赖注入函数，用于验证请求中的 Bearer Token 是否合法。
"""

from fastapi import Header

from .config import get_settings
from .errors import openai_error


async def require_auth(authorization: str | None = Header(default=None)) -> None:
    """
    验证请求的 Authorization 头中的 Bearer Token。

    作为 FastAPI 的依赖注入使用，在路由处理之前进行身份验证。

    Args:
        authorization: HTTP Authorization 请求头的值

    Raises:
        HTTPException: 401 - 缺少 Bearer Token 或 Token 无效
    """
    # 检查是否携带了 Bearer Token
    if not authorization or not authorization.startswith("Bearer "):
        raise openai_error("Missing bearer token", status_code=401, code="missing_api_key")

    # 提取 token 并与配置中的密钥进行比较
    token = authorization.removeprefix("Bearer ").strip()
    if token != get_settings().adapter_api_key:
        raise openai_error("Invalid API key", status_code=401, code="invalid_api_key")