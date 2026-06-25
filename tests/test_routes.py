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


def test_models_lists_provider_models():
    response = asyncio.run(request("GET", "/v1/models", headers={"Authorization": "Bearer public-token"}))

    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "providera/image-model-a"


def test_chat_completion_routes_generation(monkeypatch):
    captured = {}

    async def fake_call_upstream(provider, mapped, default_timeout):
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


def test_chat_completion_rejects_unknown_model():
    response = asyncio.run(request(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer public-token"},
        json={
            "model": "providera/missing-model",
            "messages": [{"role": "user", "content": "Generate a blue slide"}],
        },
    ))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "model_not_found"
