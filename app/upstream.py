"""
上游请求模块

负责向上游图像生成 API 发送请求，处理 HTTP 通信、图片文件构建、错误响应解析等。
使用共享的 httpx.AsyncClient 连接池，避免每次请求新建连接。
"""

import asyncio
import base64
import io

import httpx

from .config import MAX_IMAGE_BYTES, ProviderConfig
from .errors import openai_error
from .mapper import InputImage, MappedRequest, detect_image_mime_type

# 允许下载后通过魔数识别图片类型的通用二进制 Content-Type
_GENERIC_BINARY_MIME_TYPES = {"", "application/octet-stream", "binary/octet-stream"}


async def call_upstream(client: httpx.AsyncClient, provider: ProviderConfig, mapped: MappedRequest, default_timeout: float) -> dict:
    """
    向上游图像 API 发送请求并返回响应。

    根据 mapped.endpoint 决定调用 generations（JSON）还是 edits（multipart）接口。

    Args:
        client: 共享的 HTTP 客户端连接池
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

    try:
        if mapped.endpoint == "generations":
            # 纯文本生成：使用 JSON 请求体
            response = await client.post(
                f"{provider.base_url}/images/generations",
                headers={**headers, "Content-Type": "application/json"},
                json=mapped.json_body,
                timeout=timeout,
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
                    timeout=timeout,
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


async def build_image_files(client: httpx.AsyncClient, images: list[InputImage]) -> list[tuple[str, tuple[str, io.BytesIO, str]]]:
    """
    构建用于 multipart 上传的文件列表。

    对于仅有 URL 的图片会先下载其内容，然后封装为 BytesIO 文件流。

    Args:
        client: HTTP 客户端实例（用于下载远程图片）
        images: 输入图片列表

    Returns:
        httpx 兼容的 files 参数列表

    Raises:
        HTTPException: 图片数据缺失
    """
    files: list[tuple[str, tuple[str, io.BytesIO, str]]] = []
    for index, image in enumerate(images):
        # 如果图片只有 URL 没有数据，先下载
        if image.data is None and image.url:
            image = await download_image(client, image.url, index)
        if image.data is None:
            raise openai_error("Image data is missing", param="messages", code="invalid_image")

        # 将图片数据包装为 BytesIO 流用于 multipart 上传
        files.append(("image", (image.filename, io.BytesIO(image.data), image.mime_type or "image/png")))
    return files


async def download_image(client: httpx.AsyncClient, url: str, index: int) -> InputImage:
    """
    流式下载远程图片，带大小限制防止内存溢出。

    Args:
        client: HTTP 客户端实例
        url: 图片 URL
        index: 图片序号（用于生成文件名）

    Returns:
        InputImage: 包含下载数据的图片对象

    Raises:
        HTTPException: 下载失败、超过大小限制、HTTP 错误或响应非图片类型
    """
    try:
        # 使用流式下载，逐块读取并检查大小
        async with client.stream("GET", url, timeout=30) as response:
            if response.status_code >= 400:
                raise openai_error("Failed to download image URL", status_code=400, param="messages", code="invalid_image_url")

            # 验证响应 Content-Type 为图片类型
            mime_type = response.headers.get("content-type", "").split(";", 1)[0]
            if not mime_type.startswith("image/"):
                raise openai_error("Image URL did not return an image", status_code=400, param="messages", code="invalid_image_url")

            # 先检查 Content-Length（如果有的话）
            content_length = response.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES:
                raise openai_error("Image too large", status_code=400, param="messages", code="image_too_large")

            # 流式读取，累计检查大小
            chunks: list[bytes] = []
            total_size = 0
            async for chunk in response.aiter_bytes(chunk_size=65536):
                total_size += len(chunk)
                if total_size > MAX_IMAGE_BYTES:
                    raise openai_error("Image too large", status_code=400, param="messages", code="image_too_large")
                chunks.append(chunk)

    except httpx.HTTPError as exc:
        raise openai_error(f"Failed to download image URL: {exc}", status_code=400, param="messages", code="invalid_image_url") from exc

    # 从 MIME 类型中提取文件扩展名
    ext = mime_type.split("/", 1)[1].split("+", 1)[0] or "png"
    return InputImage(data=b"".join(chunks), mime_type=mime_type, filename=f"image-{index}.{ext}")


def _normalize_image_mime(mime_type: str) -> str:
    """规范化图片 MIME 类型（如 image/jpg -> image/jpeg）。"""
    normalized = mime_type.strip().lower()
    if normalized == "image/jpg":
        return "image/jpeg"
    return normalized


async def download_upstream_image(client: httpx.AsyncClient, url: str, timeout: float) -> tuple[bytes, str]:
    """
    流式下载上游返回的图片 URL，并识别其实际 MIME 类型。

    Args:
        client: 共享的 HTTP 客户端实例
        url: 上游返回的图片 URL（http/https）
        timeout: 下载超时时间（秒）

    Returns:
        tuple: (图片原始字节, 规范化后的图片 MIME 类型)

    Raises:
        HTTPException: 超时返回 504，下载失败/过大/非图片返回 502
    """
    try:
        async with client.stream("GET", url, timeout=timeout, follow_redirects=True) as response:
            if response.status_code >= 400:
                raise openai_error(
                    f"Failed to download upstream image (HTTP {response.status_code})",
                    status_code=502,
                    code="upstream_error",
                )

            header_mime = _normalize_image_mime(response.headers.get("content-type", "").split(";", 1)[0])
            if not header_mime.startswith("image/") and header_mime not in _GENERIC_BINARY_MIME_TYPES:
                raise openai_error(
                    "Upstream image URL did not return an image",
                    status_code=502,
                    code="invalid_upstream_response",
                )

            content_length = response.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES:
                raise openai_error("Upstream image too large", status_code=502, code="upstream_error")

            chunks: list[bytes] = []
            total_size = 0
            async for chunk in response.aiter_bytes(chunk_size=65536):
                total_size += len(chunk)
                if total_size > MAX_IMAGE_BYTES:
                    raise openai_error("Upstream image too large", status_code=502, code="upstream_error")
                chunks.append(chunk)
    except httpx.TimeoutException as exc:
        raise openai_error("Upstream image download timed out", status_code=504, code="upstream_timeout") from exc
    except httpx.HTTPError as exc:
        raise openai_error(f"Failed to download upstream image: {exc}", status_code=502, code="upstream_error") from exc

    data = b"".join(chunks)
    if not data:
        raise openai_error("Upstream image URL returned empty content", status_code=502, code="invalid_upstream_response")

    # 优先通过魔数判断真实格式，防止对象存储/CDN 返回错误的 Content-Type 或 octet-stream
    mime_type = detect_image_mime_type(data)
    if not mime_type:
        if header_mime.startswith("image/"):
            mime_type = header_mime
        else:
            raise openai_error(
                "Upstream image URL did not return a valid image",
                status_code=502,
                code="invalid_upstream_response",
            )

    return data, mime_type


async def convert_response_urls_to_b64(client: httpx.AsyncClient, upstream_response: dict, timeout: float) -> dict:
    """
    将上游 Images API 响应中所有仅包含 url 的图片项下载并转换为 base64 data URI。

    若响应项已包含 b64_json，则保持原样不重复下载。

    Args:
        client: 共享的 HTTP 客户端实例
        upstream_response: 上游 API 返回的原始 JSON 字典
        timeout: 图片下载超时时间（秒）

    Returns:
        转换后的响应字典副本
    """
    data = upstream_response.get("data")
    if not isinstance(data, list) or not data:
        return upstream_response

    async def _convert_item(item):
        if not isinstance(item, dict):
            return item
        b64_json = item.get("b64_json")
        if isinstance(b64_json, str) and b64_json:
            return item
        url = item.get("url")
        if not isinstance(url, str) or not url:
            return item
        if url.startswith("data:image/"):
            converted = {k: v for k, v in item.items() if k != "url"}
            converted["b64_json"] = url
            return converted
        if not (url.startswith("http://") or url.startswith("https://")):
            raise openai_error(
                "Upstream image URL must use http(s) or data: scheme",
                status_code=502,
                code="invalid_upstream_response",
            )
        image_bytes, mime_type = await download_upstream_image(client, url, timeout)
        b64_str = base64.b64encode(image_bytes).decode("ascii")
        converted = {k: v for k, v in item.items() if k != "url"}
        converted["b64_json"] = f"data:{mime_type};base64,{b64_str}"
        return converted

    converted_data = await asyncio.gather(*(_convert_item(item) for item in data))
    return {**upstream_response, "data": list(converted_data)}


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
