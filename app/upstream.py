"""
上游请求模块

负责向上游图像生成 API 发送请求，处理 HTTP 通信、图片文件构建、错误响应解析等。
"""

import httpx

from .config import ProviderConfig
from .errors import error_body, openai_error
from .mapper import InputImage, MappedRequest


async def call_upstream(provider: ProviderConfig, mapped: MappedRequest, default_timeout: float) -> dict:
    """
    向上游图像 API 发送请求并返回响应。

    根据 mapped.endpoint 决定调用 generations（JSON）还是 edits（multipart）接口。

    Args:
        provider: 上游提供商配置（含 base_url、api_key 等）
        mapped: 已转换的请求对象
        default_timeout: 默认超时时间（当 provider 未配置 timeout 时使用）

    Returns:
        上游 API 的 JSON 响应字典

    Raises:
        HTTPException: 请求超时、网络错误、上游返回错误或响应格式异常
    """
    # 使用提供商级别超时，若未配置则使用全局默认值
    timeout = provider.timeout or default_timeout
    headers = {"Authorization": f"Bearer {provider.api_key}"}

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            if mapped.endpoint == "generations":
                # 纯文本生成：使用 JSON 请求体
                response = await client.post(
                    f"{provider.base_url}/images/generations",
                    headers={**headers, "Content-Type": "application/json"},
                    json=mapped.json_body,
                )
            else:
                # 图片编辑：使用 multipart/form-data 上传图片
                files = await build_image_files(client, mapped.images)
                try:
                    response = await client.post(
                        f"{provider.base_url}/images/edits",
                        headers=headers,
                        data=mapped.form_data,
                        files=files,
                    )
                finally:
                    # 确保上传完成后关闭所有文件流
                    for file_tuple in files:
                        file_tuple[1][1].close()
        except httpx.TimeoutException as exc:
            raise openai_error("Upstream request timed out", status_code=504, code="upstream_timeout") from exc
        except httpx.HTTPError as exc:
            raise openai_error(f"Upstream request failed: {exc}", status_code=502, code="upstream_error") from exc

    # 检查上游 HTTP 状态码
    if response.status_code >= 400:
        raise openai_error(
            upstream_error_message(response),
            status_code=response.status_code,
            code="upstream_error",
        )

    # 解析 JSON 响应
    try:
        return response.json()
    except ValueError as exc:
        raise openai_error("Upstream response was not JSON", status_code=502, code="invalid_upstream_response") from exc


async def build_image_files(client: httpx.AsyncClient, images: list[InputImage]) -> list[tuple[str, tuple[str, object, str]]]:
    """
    构建用于 multipart 上传的文件列表。

    对于仅有 URL 的图片会先下载其内容，然后封装为 BytesIO 文件流。

    Args:
        client: HTTP 客户端实例（用于下载远程图片）
        images: 输入图片列表

    Returns:
        httpx 兼容的 files 参数列表，每项为 (field_name, (filename, file_obj, mime_type))

    Raises:
        HTTPException: 图片数据缺失
    """
    files: list[tuple[str, tuple[str, object, str]]] = []
    for index, image in enumerate(images):
        # 如果图片只有 URL 没有数据，先下载
        if image.data is None and image.url:
            image = await download_image(client, image.url, index)
        if image.data is None:
            raise openai_error("Image data is missing", param="messages", code="invalid_image")

        # 将图片数据包装为 BytesIO 流用于 multipart 上传
        import io
        files.append(("image", (image.filename, io.BytesIO(image.data), image.mime_type or "image/png")))
    return files


async def download_image(client: httpx.AsyncClient, url: str, index: int) -> InputImage:
    """
    下载远程图片并返回包含二进制数据的 InputImage 对象。

    Args:
        client: HTTP 客户端实例
        url: 图片 URL
        index: 图片序号（用于生成文件名）

    Returns:
        InputImage: 包含下载数据的图片对象

    Raises:
        HTTPException: 下载失败、HTTP 错误或响应非图片类型
    """
    try:
        response = await client.get(url)
    except httpx.HTTPError as exc:
        raise openai_error(f"Failed to download image URL: {exc}", status_code=400, param="messages", code="invalid_image_url") from exc

    if response.status_code >= 400:
        raise openai_error("Failed to download image URL", status_code=400, param="messages", code="invalid_image_url")

    # 验证响应 Content-Type 为图片类型
    mime_type = response.headers.get("content-type", "").split(";", 1)[0]
    if not mime_type.startswith("image/"):
        raise openai_error("Image URL did not return an image", status_code=400, param="messages", code="invalid_image_url")

    # 从 MIME 类型中提取文件扩展名
    ext = mime_type.split("/", 1)[1].split("+", 1)[0] or "png"
    return InputImage(data=response.content, mime_type=mime_type, filename=f"image-{index}.{ext}")


def upstream_error_message(response: httpx.Response) -> str:
    """
    从上游错误响应中提取有意义的错误信息。

    尝试解析 JSON 体中的 error.message 或顶层 message 字段，
    解析失败则回退到纯文本响应体。

    Args:
        response: 上游返回的 HTTP 响应对象

    Returns:
        提取到的错误信息字符串
    """
    try:
        body = response.json()
    except ValueError:
        # JSON 解析失败，返回原始文本
        return response.text or "Upstream request failed"

    # 尝试提取 OpenAI 标准格式的 error.message
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        # 回退到顶层 message 字段
        if isinstance(body.get("message"), str):
            return body["message"]
    return "Upstream request failed"