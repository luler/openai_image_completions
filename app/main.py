"""
FastAPI 应用主入口模块

定义路由端点和全局异常处理器，提供：
- /health 健康检查
- /v1/models 模型列表
- /v1/chat/completions 图像生成（核心功能）
"""

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .auth import require_auth
from .config import get_settings, resolve_model
from .errors import error_body
from .mapper import image_api_to_chat_response, map_chat_to_image_request
from .upstream import call_upstream

app = FastAPI(title="OpenAI Image Completions Adapter")


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    """
    全局 HTTP 异常处理器。

    将 HTTPException 转换为 OpenAI 兼容的 JSON 错误响应格式。
    如果 detail 已经是包含 error 字段的字典则直接返回，否则包装为标准格式。
    """
    detail = exc.detail
    # 如果 detail 已经是 OpenAI 格式的错误体，直接使用
    if isinstance(detail, dict) and "error" in detail:
        return JSONResponse(status_code=exc.status_code, content=detail)
    return JSONResponse(status_code=exc.status_code, content=error_body(str(detail)))


@app.exception_handler(Exception)
async def exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """
    全局未捕获异常处理器。

    捕获所有未预期的异常，返回 500 内部错误，避免暴露内部实现细节。
    """
    return JSONResponse(status_code=500, content=error_body("Internal server error", code="internal_error"))


@app.get("/health")
async def health() -> dict[str, str]:
    """健康检查端点，用于负载均衡器和容器编排的存活探测。"""
    return {"status": "ok"}


@app.get("/v1/models", dependencies=[Depends(require_auth)])
async def list_models() -> dict[str, Any]:
    """
    列出所有已配置的可用模型。

    返回格式兼容 OpenAI /v1/models 接口，模型 ID 为 "provider/model" 格式。
    """
    settings = get_settings()
    models = []
    # 遍历所有提供商及其模型，构建模型列表
    for provider in settings.providers.values():
        for model in provider.models.values():
            models.append({
                "id": f"{provider.name}/{model.name}",
                "object": "model",
                "created": 0,
                "owned_by": provider.name,
            })
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
async def chat_completions(request: Request) -> dict[str, Any]:
    """
    核心端点：将 Chat Completions 请求转换为图像生成请求。

    处理流程：
    1. 解析请求体，根据 model 字段路由到对应的提供商
    2. 将 Chat 格式请求映射为图像 API 请求
    3. 调用上游图像生成服务
    4. 将图像响应转换回 Chat Completions 格式返回
    """
    settings = get_settings()
    body = await request.json()
    # 解析 "provider/model" 格式，找到对应的提供商和模型配置
    provider, model_config = resolve_model(body.get("model", ""), settings.providers)
    # 将 Chat 格式请求映射为图像 API 请求格式
    mapped = map_chat_to_image_request(body, model_config)
    # 调用上游图像生成服务
    upstream_response = await call_upstream(provider, mapped, settings.request_timeout_seconds)
    # 将上游图像响应转换为 Chat Completions 格式
    return image_api_to_chat_response(upstream_response, body["model"])