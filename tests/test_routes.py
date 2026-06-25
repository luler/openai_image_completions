import asyncio

import httpx

from app.main import app


async def request(method, url, **kwargs):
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
