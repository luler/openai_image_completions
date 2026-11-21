import asyncio
import base64

import httpx

from app.main import app, lifespan


async def request(method, url, **kwargs):
    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, url, **kwargs)


def test_models_requires_auth():
    response = asyncio.run(request("GET", "/v1/models"))

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "missing_api_key"


def test_models_lists_providers():
    response = asyncio.run(request("GET", "/v1/models", headers={"Authorization": "Bearer public-token"}))

    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "providera"


def test_chat_completion_routes_generation(monkeypatch):
    captured = {}

    async def fake_call_upstream(client, provider, mapped, default_timeout):
        captured["provider"] = provider
        captured["mapped"] = mapped
        captured["timeout"] = default_timeout
        return {"data": [{"b64_json": "abc123"}]}

    monkeypatch.setattr("app.main.call_upstream", fake_call_upstream)

    response = asyncio.run(request(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer public-token"},
        json={
            "model": "providera/image-model-a",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Generate a blue slide"}]}],
            "modalities": ["text", "image"],
        },
    ))

    assert response.status_code == 200
    assert captured["provider"].name == "providera"
    assert captured["mapped"].endpoint == "generations"
    assert captured["mapped"].json_body["model"] == "image-model-a"
    assert response.json()["choices"][0]["message"]["content"][0]["image_url"]["url"] == "data:image/png;base64,abc123"


def test_chat_completion_with_max_pixels(monkeypatch):
    captured = {}

    async def fake_call_upstream(client, provider, mapped, default_timeout):
        captured["mapped"] = mapped
        return {"data": [{"b64_json": "abc123"}]}

    monkeypatch.setattr("app.main.call_upstream", fake_call_upstream)

    response = asyncio.run(request(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer public-token"},
        json={
            "model": "providera/image-model-a:1920",
            "messages": [{"role": "user", "content": "画一张图，比例16:9"}],
        },
    ))

    assert response.status_code == 200
    assert captured["mapped"].json_body["model"] == "image-model-a"
    assert captured["mapped"].json_body["size"] == "1920x1080"


def test_chat_completion_rejects_unknown_provider():
    response = asyncio.run(request(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer public-token"},
        json={
            "model": "unknown/some-model",
            "messages": [{"role": "user", "content": "Generate a blue slide"}],
        },
    ))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unknown_provider"


def test_chat_completion_keeps_url_without_b64_json_option(monkeypatch):
    async def fake_call_upstream(client, provider, mapped, default_timeout):
        return {"data": [{"url": "https://cdn.example.com/generated.png"}]}

    monkeypatch.setattr("app.main.call_upstream", fake_call_upstream)

    response = asyncio.run(request(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer public-token"},
        json={
            "model": "providera/gpt-image-2:1920",
            "messages": [{"role": "user", "content": "画一张图，比例16:9"}],
        },
    ))

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"][0]["image_url"]["url"] == "https://cdn.example.com/generated.png"


def test_chat_completion_converts_url_to_b64_with_option(monkeypatch):
    captured = {}
    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"

    async def fake_call_upstream(client, provider, mapped, default_timeout):
        captured["mapped"] = mapped
        return {"data": [{"url": "https://cdn.example.com/generated.jpg"}]}

    def mock_image_download(req: httpx.Request) -> httpx.Response:
        captured["downloaded_url"] = str(req.url)
        return httpx.Response(200, content=jpeg_bytes, headers={"content-type": "image/jpeg"})

    monkeypatch.setattr("app.main.call_upstream", fake_call_upstream)

    async def run_request():
        app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_image_download))
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer public-token"},
                    json={
                        "model": "providera/gpt-image-2:1920/b64_json",
                        "messages": [{"role": "user", "content": "画一张图，比例16:9"}],
                    },
                )
        finally:
            await app.state.http_client.aclose()

    response = asyncio.run(run_request())

    expected_data_uri = f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode()}"
    assert response.status_code == 200
    assert captured["mapped"].json_body["model"] == "gpt-image-2"
    assert captured["mapped"].json_body["size"] == "1920x1080"
    assert "response_format" not in captured["mapped"].json_body
    assert captured["downloaded_url"] == "https://cdn.example.com/generated.jpg"
    body = response.json()
    assert body["model"] == "providera/gpt-image-2:1920/b64_json"
    assert body["choices"][0]["message"]["content"][0]["image_url"]["url"] == expected_data_uri
    assert body["choices"][0]["message"]["images"][0]["image_url"]["url"] == expected_data_uri


def test_chat_completion_rejects_unsupported_model_option():
    response = asyncio.run(request(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer public-token"},
        json={
            "model": "providera/gpt-image-2:1920/b64_json,xxx",
            "messages": [{"role": "user", "content": "Generate a blue slide"}],
        },
    ))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_model_option"
