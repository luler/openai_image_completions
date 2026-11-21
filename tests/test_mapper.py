import base64

import pytest

from app.config import ModelConfig, ProviderConfig, resolve_model
from app.mapper import image_api_to_chat_response, map_chat_to_image_request


ONE_PIXEL_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
)
ONE_PIXEL_PNG = base64.b64encode(ONE_PIXEL_PNG_BYTES).decode()
MINIMAL_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9").decode()
MINIMAL_WEBP_B64 = base64.b64encode(b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00").decode()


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
    assert model_config.options == frozenset()
    assert model_config.convert_url_to_b64 is False


@pytest.mark.parametrize(
    ("raw_model", "expected_name", "expected_max_pixels", "expected_b64"),
    [
        ("providera/gpt-image-2/b64_json", "gpt-image-2", None, True),
        ("providera/gpt-image-2:1920/b64_json", "gpt-image-2", 1920, True),
        ("providera/gpt-image-2:1920/B64_JSON", "gpt-image-2", 1920, True),
        ("providera/black-forest-labs/FLUX.1-schnell", "black-forest-labs/FLUX.1-schnell", None, False),
        ("providera/black-forest-labs/FLUX.1-schnell:1920", "black-forest-labs/FLUX.1-schnell", 1920, False),
        ("providera/black-forest-labs/FLUX.1-schnell/b64_json", "black-forest-labs/FLUX.1-schnell", None, True),
        ("providera/black-forest-labs/FLUX.1-schnell:1920/b64_json", "black-forest-labs/FLUX.1-schnell", 1920, True),
    ],
)
def test_model_with_options_and_slashed_names(raw_model, expected_name, expected_max_pixels, expected_b64):
    provider = ProviderConfig(
        name="providera",
        base_url="https://provider-a.example.com/v1",
        api_key="secret",
    )

    resolved_provider, model_config = resolve_model(raw_model, {"providera": provider})

    assert resolved_provider is provider
    assert model_config.name == expected_name
    assert model_config.max_pixels == expected_max_pixels
    assert model_config.convert_url_to_b64 is expected_b64


@pytest.mark.parametrize(
    ("raw_model", "expected_code"),
    [
        ("providera/gpt-image-2:1920/b64_json,xxx", "invalid_model_option"),
        ("providera/gpt-image-2/b64_json,xxx", "invalid_model_option"),
        ("providera/gpt-image-2:1920/xxx", "invalid_model_option"),
        ("providera/gpt-image-2:1920/", "invalid_model_option"),
        ("providera/gpt-image-2/b64_json,", "invalid_model_option"),
        ("providera//b64_json", "invalid_model"),
        ("providera/:1920/b64_json", "invalid_model"),
    ],
)
def test_model_with_invalid_options_raises_openai_error(raw_model, expected_code):
    provider = ProviderConfig(
        name="providera",
        base_url="https://provider-a.example.com/v1",
        api_key="secret",
    )

    with pytest.raises(Exception) as exc_info:
        resolve_model(raw_model, {"providera": provider})

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["error"]["code"] == expected_code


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


def test_upstream_b64_response_detects_jpeg_and_webp_mime_types():
    jpeg_resp = image_api_to_chat_response(
        {"data": [{"b64_json": MINIMAL_JPEG_B64}]},
        "providera/image-model-a",
    )
    webp_resp = image_api_to_chat_response(
        {"data": [{"b64_json": MINIMAL_WEBP_B64}]},
        "providera/image-model-a",
    )
    output_format_resp = image_api_to_chat_response(
        {"output_format": "webp", "data": [{"b64_json": "abc123"}]},
        "providera/image-model-a",
    )

    assert jpeg_resp["choices"][0]["message"]["content"][0]["image_url"]["url"] == f"data:image/jpeg;base64,{MINIMAL_JPEG_B64}"
    assert webp_resp["choices"][0]["message"]["content"][0]["image_url"]["url"] == f"data:image/webp;base64,{MINIMAL_WEBP_B64}"
    assert output_format_resp["choices"][0]["message"]["content"][0]["image_url"]["url"] == "data:image/webp;base64,abc123"


def test_upstream_url_response_passes_url_through_without_conversion():
    response = image_api_to_chat_response(
        {"data": [{"url": "https://example.com/generated.png"}]},
        "providera/image-model-a",
    )

    assert response["choices"][0]["message"]["content"][0]["image_url"]["url"] == "https://example.com/generated.png"
