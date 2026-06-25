import base64

import pytest

from app.config import ModelConfig, ProviderConfig, resolve_model
from app.mapper import image_api_to_chat_response, map_chat_to_image_request


ONE_PIXEL_PNG = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
).decode()


def test_text_only_request_maps_to_generations():
    mapped = map_chat_to_image_request(
        {
            "model": "providera/image-model-a",
            "messages": [
                {"role": "system", "content": "aspect_ratio=16:9"},
                {"role": "user", "content": [{"type": "text", "text": "Generate a blue slide"}]},
            ],
            "extra_body": {"aspect_ratio": "16:9", "generationConfig": {"imageConfig": {}}},
        },
        ModelConfig(name="image-model-a"),
    )

    assert mapped.endpoint == "generations"
    assert mapped.images == []
    assert mapped.json_body["model"] == "image-model-a"
    assert "Generate a blue slide" in mapped.json_body["prompt"]
    assert mapped.json_body["size"] == "1536x1024"
    assert "aspect_ratio" not in mapped.json_body
    assert "resolution" not in mapped.json_body
    assert "generationConfig" not in mapped.json_body


def test_model_max_pixels_controls_computed_size():
    mapped = map_chat_to_image_request(
        {
            "model": "providera/image-model-a",
            "messages": [
                {"role": "system", "content": "请生成 16比9 的图片"},
                {"role": "user", "content": [{"type": "text", "text": "Generate a blue slide"}]},
            ],
            "extra_body": {},
        },
        ModelConfig(name="image-model-a", max_pixels=1920),
    )

    assert mapped.json_body["size"] == "1920x1080"


def test_image_url_request_maps_to_edits():
    mapped = map_chat_to_image_request(
        {
            "model": "providera/image-model-a",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ONE_PIXEL_PNG}"}},
                        {"type": "text", "text": "Edit this into a clean slide"},
                    ],
                }
            ],
            "extra_body": {"size": "1024x1024", "response_format": "b64_json"},
        },
        ModelConfig(name="image-model-a"),
    )

    assert mapped.endpoint == "edits"
    assert mapped.form_data["model"] == "image-model-a"
    assert mapped.form_data["prompt"] == "Edit this into a clean slide"
    assert mapped.form_data["size"] == "1024x1024"
    assert len(mapped.images) == 1
    assert mapped.images[0].mime_type == "image/png"
    assert mapped.images[0].data


def test_provider_model_routing():
    provider = ProviderConfig(
        name="providera",
        base_url="https://provider-a.example.com/v1",
        api_key="secret",
    )

    resolved_provider, model_config = resolve_model("providera/image-model-a", {"providera": provider})

    assert resolved_provider is provider
    assert model_config.name == "image-model-a"
    assert model_config.max_pixels is None


def test_model_with_max_pixels_suffix():
    provider = ProviderConfig(
        name="providera",
        base_url="https://provider-a.example.com/v1",
        api_key="secret",
    )

    resolved_provider, model_config = resolve_model("providera/image-model-a:1920", {"providera": provider})

    assert resolved_provider is provider
    assert model_config.name == "image-model-a"
    assert model_config.max_pixels == 1920


def test_unknown_provider_raises_openai_error():
    with pytest.raises(Exception) as exc_info:
        resolve_model("missing/image-model-a", {})

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["error"]["code"] == "unknown_provider"


def test_upstream_b64_response_maps_to_chat_completion_image_url():
    response = image_api_to_chat_response(
        {"data": [{"b64_json": ONE_PIXEL_PNG}]},
        "providera/image-model-a",
    )

    message = response["choices"][0]["message"]
    image_url = message["content"][0]["image_url"]["url"]

    assert response["object"] == "chat.completion"
    assert response["model"] == "providera/image-model-a"
    assert image_url.startswith("data:image/png;base64,")
    assert message["images"][0]["image_url"]["url"] == image_url
