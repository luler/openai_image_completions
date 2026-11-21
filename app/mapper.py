"""
请求映射模块

负责将 OpenAI Chat Completions API 请求格式转换为上游图像生成 API 的请求格式，
并将上游图像 API 的响应转换回 Chat Completions 兼容的响应格式。
"""

import base64
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .config import MAX_IMAGE_BYTES, MAX_IMAGES, MAX_MESSAGES, ModelConfig
from .errors import openai_error

# 匹配 data URI 格式的图片（如 data:image/png;base64,xxxxx）
DATA_URL_RE = re.compile(r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+);base64,(?P<data>.+)$", re.DOTALL)

# 匹配宽高比表达式（如 16:9、4：3、1.5比1、16x9）
ASPECT_RATIO_RE = re.compile(r"(?<!\d)(?P<width>\d+(?:\.\d+)?)\s*(?::|：|比|[xX×*])\s*(?P<height>\d+(?:\.\d+)?)(?!\d)")

# 像素尺寸判定阈值：宽高均大于此值时视为直接尺寸而非宽高比
_SIZE_THRESHOLD = 64

# 允许从 extra_body 直通到上游 API 的字段白名单
PASSTHROUGH_FIELDS = {
    "background",
    "moderation",
    "n",
    "output_compression",
    "output_format",
    "quality",
    "size",
    "style",
    "user",
}


@dataclass
class InputImage:
    """输入图片数据，支持 base64 数据或 URL 引用两种形式。"""
    data: bytes | None = None       # 图片二进制数据（base64 解码后）
    mime_type: str | None = None    # MIME 类型（如 image/png）
    url: str | None = None          # 图片 URL（用于远程下载）
    filename: str = "image.png"     # 文件名（用于 multipart 上传）


@dataclass
class MappedRequest:
    """转换后的上游请求数据结构。"""
    endpoint: str                   # 目标端点："generations" 或 "edits"
    model: str                      # 上游模型名称
    prompt: str                     # 提取出的提示词文本
    json_body: dict[str, Any] | None = None      # JSON 请求体（用于 generations）
    form_data: dict[str, str] | None = None      # 表单数据（用于 edits）
    images: list[InputImage] = field(default_factory=list)  # 附带的图片列表


def extract_chat_payload(request: dict[str, Any]) -> tuple[str, list[InputImage]]:
    """
    从 Chat Completions 请求体中提取文本提示词和图片列表。

    遍历所有 messages，收集文本内容拼接为 prompt，提取 image_url 类型的内容块。

    Args:
        request: Chat Completions 格式的请求字典

    Returns:
        tuple: (合并后的提示词文本, 图片列表)

    Raises:
        HTTPException: messages 格式错误或无可用的提示词文本
    """
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise openai_error("messages must be an array", param="messages")

    # 限制消息数量，防止拼接出巨大 prompt
    if len(messages) > MAX_MESSAGES:
        raise openai_error(f"Too many messages (max {MAX_MESSAGES})", param="messages", code="too_many_messages")

    text_parts: list[str] = []
    images: list[InputImage] = []

    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        # 处理纯字符串格式的 content
        if isinstance(content, str) and content.strip():
            text_parts.append(content.strip())
        # 处理数组格式的 content（多模态内容块）
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type == "text":
                    # 提取文本块
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        text_parts.append(text.strip())
                elif part_type == "image_url":
                    # 限制图片数量
                    if len(images) >= MAX_IMAGES:
                        raise openai_error(f"Too many images (max {MAX_IMAGES})", param="messages", code="too_many_images")
                    # 提取图片 URL 块
                    image_url = part.get("image_url")
                    url = image_url.get("url") if isinstance(image_url, dict) else None
                    if isinstance(url, str) and url:
                        images.append(parse_image_url(url))

    # 将所有文本块用双换行符连接为最终 prompt
    prompt = "\n\n".join(text_parts).strip()
    if not prompt:
        raise openai_error("No usable prompt text found", param="messages", code="missing_prompt")

    return prompt, images


def parse_image_url(url: str) -> InputImage:
    """
    解析图片 URL，支持 data URI（base64 内嵌）和 http(s) 远程链接。

    Args:
        url: 图片 URL 字符串

    Returns:
        InputImage: 解析后的图片对象

    Raises:
        HTTPException: base64 数据无效或 URL 格式不支持
    """
    # 尝试匹配 data URI 格式
    match = DATA_URL_RE.match(url)
    if match:
        raw_data = match.group("data")
        # 检查 base64 数据大小（base64 编码后约为原始数据的 4/3 倍）
        if len(raw_data) > MAX_IMAGE_BYTES * 4 // 3 + 100:
            raise openai_error("Image data too large", param="messages", code="image_too_large")
        try:
            data = base64.b64decode(raw_data, validate=True)
        except ValueError as exc:
            raise openai_error("Invalid base64 image data", param="messages", code="invalid_image") from exc
        if len(data) > MAX_IMAGE_BYTES:
            raise openai_error("Image data too large", param="messages", code="image_too_large")
        mime_type = match.group("mime")
        # 从 MIME 类型中提取文件扩展名
        ext = mime_type.split("/", 1)[1].split("+", 1)[0]
        return InputImage(data=data, mime_type=mime_type, filename=f"image.{ext}")

    # 处理 http/https URL（后续由 upstream 模块下载）
    if url.startswith("http://") or url.startswith("https://"):
        return InputImage(url=url)

    raise openai_error("Only data: image URLs and http(s) image URLs are supported", param="messages", code="unsupported_image_url")


def map_chat_to_image_request(request: dict[str, Any], model_config: ModelConfig) -> MappedRequest:
    """
    将 Chat Completions 请求转换为上游图像 API 请求。

    根据是否包含图片决定使用 generations（纯文本生成）还是 edits（图片编辑）端点。

    Args:
        request: Chat Completions 格式的请求字典
        model_config: 目标模型配置

    Returns:
        MappedRequest: 转换后的请求对象
    """
    prompt, images = extract_chat_payload(request)
    params = image_params(request, model_config, prompt)

    if images:
        # 有图片时使用 edits 端点，需要 multipart/form-data 格式
        form_data = {"model": model_config.name, "prompt": prompt, **stringify_form_params(params)}
        return MappedRequest(endpoint="edits", model=model_config.name, prompt=prompt, form_data=form_data, images=images)

    # 无图片时使用 generations 端点，JSON 格式请求
    body = {"model": model_config.name, "prompt": prompt, "n": 1, "size": "1024x1024"}
    body.update(params)
    return MappedRequest(endpoint="generations", model=model_config.name, prompt=prompt, json_body=body)


def image_params(request: dict[str, Any], model_config: ModelConfig, prompt: str) -> dict[str, Any]:
    """
    从请求中提取图像生成参数。

    优先级顺序：extra_body 中的直通字段 -> 从宽高比推算的 size -> 请求顶层字段。

    Args:
        request: 原始请求字典
        model_config: 模型配置（含 max_pixels 限制）
        prompt: 提示词文本（用于从中提取宽高比）

    Returns:
        提取到的参数字典
    """
    params: dict[str, Any] = {}
    # 从 extra_body 中提取白名单内的直通字段
    extra_body = request.get("extra_body")
    if isinstance(extra_body, dict):
        for key, value in extra_body.items():
            if key in PASSTHROUGH_FIELDS:
                params[key] = value

    # 如果未显式指定 size，先尝试提取直接尺寸，再尝试从宽高比推算
    if "size" not in params:
        explicit_size = extract_explicit_size(request, prompt)
        if explicit_size:
            params["size"] = explicit_size
        else:
            aspect_ratio = aspect_ratio_from_request(request, prompt)
            size = size_for_aspect_ratio(aspect_ratio, model_config.max_pixels)
            if size:
                params["size"] = size

    # 请求顶层的标准字段可以覆盖上述参数
    for key in ("n", "quality", "size", "style", "user"):
        if key in request:
            params[key] = request[key]

    return params


def aspect_ratio_from_request(request: dict[str, Any], prompt: str) -> str | None:
    """
    从请求中获取宽高比，按优先级依次查找：
    1. extra_body.aspect_ratio
    2. extra_body.generationConfig.imageConfig.aspectRatio（兼容 Gemini 格式）
    3. 从 prompt 文本中正则提取

    Args:
        request: 原始请求字典
        prompt: 提示词文本

    Returns:
        标准化的宽高比字符串（如 "16:9"），或 None
    """
    extra_body = request.get("extra_body")
    if isinstance(extra_body, dict):
        # 优先检查 extra_body 顶层的 aspect_ratio
        aspect_ratio = extra_body.get("aspect_ratio")
        if isinstance(aspect_ratio, str) and aspect_ratio.strip():
            return normalize_aspect_ratio(aspect_ratio)

        # 兼容 Gemini 格式的嵌套配置
        generation_config = extra_body.get("generationConfig")
        if isinstance(generation_config, dict):
            image_config = generation_config.get("imageConfig")
            if isinstance(image_config, dict):
                aspect_ratio = image_config.get("aspectRatio")
                if isinstance(aspect_ratio, str) and aspect_ratio.strip():
                    return normalize_aspect_ratio(aspect_ratio)

    # 最后尝试从提示词文本中提取宽高比
    return extract_aspect_ratio(prompt)


def normalize_aspect_ratio(value: str) -> str | None:
    """
    标准化宽高比字符串为 "宽:高" 格式。

    Args:
        value: 原始宽高比字符串

    Returns:
        标准化格式字符串，或匹配失败返回 None
    """
    match = ASPECT_RATIO_RE.search(value)
    if not match:
        return None
    return f"{match.group('width')}:{match.group('height')}"


def extract_aspect_ratio(text: str) -> str | None:
    """
    从文本中正则提取宽高比表达式（排除直接尺寸规格）。

    支持格式如 "16:9"、"4：3"、"1.5比1"、"16x9" 等。
    当两个数值都大于 _SIZE_THRESHOLD 时视为直接尺寸而非宽高比，返回 None。

    Args:
        text: 待搜索的文本

    Returns:
        提取到的宽高比字符串，或 None
    """
    match = ASPECT_RATIO_RE.search(text)
    if not match:
        return None
    width = float(match.group("width"))
    height = float(match.group("height"))
    # 两个数值都较大时视为直接尺寸规格，不作为宽高比处理
    if width > _SIZE_THRESHOLD and height > _SIZE_THRESHOLD:
        return None
    return f"{match.group('width')}:{match.group('height')}"


def extract_explicit_size(request: dict[str, Any], prompt: str) -> str | None:
    """
    从 prompt 中提取明确的像素尺寸规格（如 1024x1024、1024*1536）。

    当匹配到的两个数值都大于 _SIZE_THRESHOLD 时，视为直接尺寸规格。

    Args:
        request: 原始请求字典（保留参数以便后续扩展）
        prompt: 提示词文本

    Returns:
        尺寸字符串（如 "1024x1024"），或 None
    """
    # 从 prompt 中正则提取显式尺寸
    match = ASPECT_RATIO_RE.search(prompt)
    if match:
        width = float(match.group("width"))
        height = float(match.group("height"))
        # 仅当两个数值都较大时才认为是像素尺寸
        if width > _SIZE_THRESHOLD and height > _SIZE_THRESHOLD:
            return f"{int(width)}x{int(height)}"
    return None


def size_for_aspect_ratio(aspect_ratio: str | None, max_pixels: int | None = None) -> str | None:
    """
    根据宽高比计算图片尺寸字符串。

    如果指定了 max_pixels，则动态计算最大面积下的尺寸；
    否则从预定义的常用尺寸映射中查找。

    Args:
        aspect_ratio: 宽高比字符串（如 "16:9"）
        max_pixels: 单边最大像素数限制

    Returns:
        尺寸字符串（如 "1536x1024"），或 None
    """
    if not aspect_ratio:
        return None
    if max_pixels:
        return size_from_aspect_ratio(aspect_ratio, max_pixels)
    # 无 max_pixels 时使用预定义的常用尺寸
    default_sizes = {
        "1:1": "1024x1024",
        "16:9": "1536x1024",
        "9:16": "1024x1536",
        "4:3": "1536x1024",
        "3:4": "1024x1536",
    }
    return default_sizes.get(aspect_ratio)


def size_from_aspect_ratio(aspect_ratio: str, max_pixels: int) -> str | None:
    """
    根据宽高比和最大像素限制动态计算图片尺寸。

    在不超过 max_pixels x max_pixels 总面积的约束下，
    计算保持宽高比的最大尺寸。

    Args:
        aspect_ratio: 宽高比字符串（如 "16:9"）
        max_pixels: 单边最大像素数

    Returns:
        尺寸字符串（如 "1920x1080"），或解析失败返回 None
    """
    try:
        width_ratio, height_ratio = [float(part) for part in aspect_ratio.split(":", 1)]
    except ValueError:
        return None

    if width_ratio <= 0 or height_ratio <= 0:
        return None

    # 基于最大面积和宽高比计算初始宽度
    max_area = max_pixels * max_pixels
    ratio = width_ratio / height_ratio
    width = int(math.sqrt(max_area * ratio))
    height = int(width / ratio)
    # 确保宽度不超过 max_pixels
    if width > max_pixels:
        width = max_pixels
        height = int(width / ratio)
    # 确保高度不超过 max_pixels
    if height > max_pixels:
        height = max_pixels
        width = int(height * ratio)
    return f"{width}x{height}"


def stringify_form_params(params: dict[str, Any]) -> dict[str, str]:
    """
    将参数字典中的值转换为字符串，用于 multipart 表单提交。

    字典和列表类型的值会被 JSON 序列化，其余值直接转为字符串。

    Args:
        params: 原始参数字典

    Returns:
        所有值为字符串的参数字典
    """
    result: dict[str, str] = {}
    for key, value in params.items():
        if isinstance(value, (dict, list)):
            result[key] = json.dumps(value, ensure_ascii=False)
        elif value is not None:
            result[key] = str(value)
    return result


# output_format 到标准图片 MIME 类型的映射
OUTPUT_FORMAT_TO_MIME = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "avif": "image/avif",
}


def detect_image_mime_type(data: bytes) -> str | None:
    """
    根据图片二进制魔数检测实际 MIME 类型。

    Args:
        data: 图片原始字节（至少前 12 字节即可）

    Returns:
        标准 MIME 类型（如 image/png、image/jpeg、image/webp），无法识别返回 None
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"avif", b"avis"):
        return "image/avif"
    return None


def detect_mime_type_from_b64(b64_data: str) -> str | None:
    """仅解码 base64 前缀字节以快速检测图片 MIME 类型。"""
    sample = b64_data.lstrip()[:24]
    if len(sample) < 4:
        return None
    # 截取 4 的倍数长度用于解码前缀魔数
    aligned_len = (len(sample) // 4) * 4
    try:
        prefix = base64.b64decode(sample[:aligned_len], validate=False)
    except ValueError:
        return None
    return detect_image_mime_type(prefix)


def mime_type_from_output_format(output_format: Any) -> str | None:
    """将上游响应中的 output_format 字段映射为 MIME 类型。"""
    if not isinstance(output_format, str):
        return None
    return OUTPUT_FORMAT_TO_MIME.get(output_format.strip().lower())


def image_api_to_chat_response(upstream_response: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """
    将上游图像 API 的响应转换为 OpenAI Chat Completions 兼容的响应格式。

    Args:
        upstream_response: 上游 API 返回的原始响应字典
        requested_model: 客户端请求的模型标识符（原样回传）

    Returns:
        Chat Completions 格式的响应字典

    Raises:
        HTTPException: 上游响应中无有效数据或图片
    """
    data = upstream_response.get("data")
    if not isinstance(data, list) or not data:
        raise openai_error("Upstream image response did not contain data", status_code=502, code="invalid_upstream_response")

    output_format = upstream_response.get("output_format")

    # 遍历上游返回的图片数据，转换为 content 内容块
    content: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        image_url = image_item_to_url(item, output_format=output_format)
        if image_url:
            part = {"type": "image_url", "image_url": {"url": image_url}}
            content.append(part)
            images.append({"image_url": {"url": image_url}})

    if not content:
        raise openai_error("Upstream image response did not contain an image", status_code=502, code="invalid_upstream_response")

    # 构建 Chat Completions 标准响应结构
    return {
        "id": f"chatcmpl-img-adapter-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "images": images,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def image_item_to_url(item: dict[str, Any], output_format: Any = None) -> str | None:
    """
    从上游响应的单个 data 项中提取图片 URL。

    优先使用 b64_json（转为 data URI，MIME 类型优先按实际图片格式识别），其次使用 url 字段。

    Args:
        item: 上游响应 data 数组中的单个元素
        output_format: 上游响应顶层的 output_format（可选）

    Returns:
        图片 URL 字符串（data URI 或 http URL），或 None
    """
    # 优先处理 base64 编码的图片数据
    b64_json = item.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        # 如果已经是完整的 data URI 则直接返回
        if b64_json.startswith("data:image/"):
            return b64_json
        # 优先根据图片魔数和 output_format 确定 MIME 类型，默认回退为 image/png
        mime_type = (
            detect_mime_type_from_b64(b64_json)
            or mime_type_from_output_format(item.get("output_format") or output_format)
            or "image/png"
        )
        return f"data:{mime_type};base64,{b64_json}"

    # 其次使用直接的 URL
    url = item.get("url")
    if isinstance(url, str) and url:
        return url

    return None