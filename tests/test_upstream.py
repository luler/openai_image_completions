import asyncio
import base64

import httpx
import pytest

from app import upstream
from app.upstream import convert_response_urls_to_b64

PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
WEBP_BYTES = b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00"


def _run_convert(handler, upstream_response, timeout=30.0):
    async def _inner():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await convert_response_urls_to_b64(client, upstream_response, timeout=timeout)

    return asyncio.run(_inner())


def test_convert_url_to_b64_supports_multiple_formats_and_redirects():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url == httpx.URL("https://cdn.example.com/redirect.png"):
            return httpx.Response(302, headers={"location": "https://cdn.example.com/final.png"})
        if request.url == httpx.URL("https://cdn.example.com/final.png"):
            return httpx.Response(200, content=PNG_BYTES, headers={"content-type": "image/png"})
        if request.url == httpx.URL("https://cdn.example.com/photo.jpg"):
            # 模拟对象存储返回 application/octet-stream，应通过魔数识别为 image/jpeg
            return httpx.Response(200, content=JPEG_BYTES, headers={"content-type": "application/octet-stream"})
        if request.url == httpx.URL("https://cdn.example.com/mislabeled.webp"):
            # 模拟 CDN 返回错误的 image/png 头，应以魔数 image/webp 为准
            return httpx.Response(200, content=WEBP_BYTES, headers={"content-type": "image/png"})
        return httpx.Response(404)

    result = _run_convert(
        handler,
        {
            "created": 1713833628,
            "data": [
                {"url": "https://cdn.example.com/redirect.png", "revised_prompt": "a slide"},
                {"url": "https://cdn.example.com/photo.jpg"},
                {"url": "https://cdn.example.com/mislabeled.webp"},
            ],
        },
    )

    assert len(result["data"]) == 3
    assert result["data"][0]["b64_json"] == f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"
    assert result["data"][0]["revised_prompt"] == "a slide"
    assert "url" not in result["data"][0]
    assert result["data"][1]["b64_json"] == f"data:image/jpeg;base64,{base64.b64encode(JPEG_BYTES).decode()}"
    assert result["data"][2]["b64_json"] == f"data:image/webp;base64,{base64.b64encode(WEBP_BYTES).decode()}"


def test_convert_preserves_existing_b64_and_data_uri_without_http_calls():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    png_b64 = base64.b64encode(PNG_BYTES).decode()
    data_uri = f"data:image/jpeg;base64,{base64.b64encode(JPEG_BYTES).decode()}"
    result = _run_convert(
        handler,
        {
            "data": [
                {"b64_json": png_b64, "url": "https://cdn.example.com/ignored.png"},
                {"url": data_uri},
            ]
        },
    )

    assert called is False
    assert result["data"][0]["b64_json"] == png_b64
    assert result["data"][1]["b64_json"] == data_uri
    assert "url" not in result["data"][1]


def test_convert_rejects_http_error_from_image_url():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    with pytest.raises(Exception) as exc_info:
        _run_convert(handler, {"data": [{"url": "https://cdn.example.com/missing.png"}]})

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail["error"]["code"] == "upstream_error"


def test_convert_rejects_non_image_content_type():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>error</html>", headers={"content-type": "text/html"})

    with pytest.raises(Exception) as exc_info:
        _run_convert(handler, {"data": [{"url": "https://cdn.example.com/error.html"}]})

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail["error"]["code"] == "invalid_upstream_response"


def test_convert_rejects_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(Exception) as exc_info:
        _run_convert(handler, {"data": [{"url": "https://cdn.example.com/slow.png"}]})

    assert exc_info.value.status_code == 504
    assert exc_info.value.detail["error"]["code"] == "upstream_timeout"


def test_convert_rejects_oversized_image(monkeypatch):
    monkeypatch.setattr(upstream, "MAX_IMAGE_BYTES", 10)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=PNG_BYTES, headers={"content-type": "image/png"})

    with pytest.raises(Exception) as exc_info:
        _run_convert(handler, {"data": [{"url": "https://cdn.example.com/large.png"}]})

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail["error"]["code"] == "upstream_error"


def test_convert_rejects_empty_and_unsupported_scheme():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "image/png"})

    with pytest.raises(Exception) as exc_info:
        _run_convert(handler, {"data": [{"url": "https://cdn.example.com/empty.png"}]})
    assert exc_info.value.status_code == 502

    with pytest.raises(Exception) as exc_info:
        _run_convert(handler, {"data": [{"url": "ftp://cdn.example.com/image.png"}]})
    assert exc_info.value.status_code == 502
