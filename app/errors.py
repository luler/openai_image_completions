"""
错误处理模块

提供统一的 OpenAI 兼容错误响应格式，包括 HTTPException 包装和纯字典格式的错误体构建。
"""

from fastapi import HTTPException


def openai_error(message: str, status_code: int = 400, error_type: str = "invalid_request_error", param: str | None = None, code: str | None = None) -> HTTPException:
    """
    创建一个符合 OpenAI API 错误格式的 HTTPException。

    Args:
        message: 错误描述信息
        status_code: HTTP 状态码，默认 400
        error_type: 错误类型，默认 invalid_request_error
        param: 引发错误的参数名称（可选）
        code: 错误代码标识（可选）

    Returns:
        HTTPException: 包含 OpenAI 格式错误体的异常对象
    """
    # 将错误信息封装为 OpenAI 标准 error 结构体
    return HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


def error_body(message: str, error_type: str = "invalid_request_error", param: str | None = None, code: str | None = None) -> dict:
    """
    构建 OpenAI 兼容的错误响应字典（不抛异常，用于直接返回 JSONResponse）。

    Args:
        message: 错误描述信息
        error_type: 错误类型，默认 invalid_request_error
        param: 引发错误的参数名称（可选）
        code: 错误代码标识（可选）

    Returns:
        dict: 符合 OpenAI 错误格式的字典
    """
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }