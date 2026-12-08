"""Tests for Gemini Vision API client wrapper and error handling."""

from __future__ import annotations

import json

import httpx2
import pytest
from google.genai.errors import APIError

from tests.conftest import FakeGenAIClient, make_plastic_bottle_bytes
from waste_classifier.categories import CategoryConfig
from waste_classifier.exceptions import (
    EmptyAIResponseError,
    GeminiAPIError,
    GeminiNetworkError,
    GeminiTimeoutError,
    MissingAPIKeyError,
)
from waste_classifier.gemini_client import GeminiWasteClassifier
from waste_classifier.preprocessing import preprocess_image


def test_missing_api_key_raises_error(default_category_config: CategoryConfig) -> None:
    preprocessed = preprocess_image(make_plastic_bottle_bytes())
    classifier = GeminiWasteClassifier(api_key=None)
    with pytest.raises(MissingAPIKeyError):
        classifier.analyze_image(preprocessed, default_category_config)


def test_analyze_image_passes_structured_schema_and_jpeg_bytes(
    default_category_config: CategoryConfig,
) -> None:
    preprocessed = preprocess_image(make_plastic_bottle_bytes())
    fake_payload = json.dumps(
        {
            "items": [
                {
                    "label": "Plastic water bottle",
                    "description": "Clear plastic bottle with blue cap",
                    "detection_confidence": 0.97,
                    "category": default_category_config.category_names[0],
                    "classification_confidence": 0.94,
                    "box_2d": [100, 380, 850, 600],
                }
            ]
        }
    )
    fake_client = FakeGenAIClient(fake_payload)
    classifier = GeminiWasteClassifier(
        api_key="secret-key-abc",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    raw_text = classifier.analyze_image(preprocessed, default_category_config)
    assert raw_text == fake_payload
    assert len(fake_client.models.calls) == 1

    call = fake_client.models.calls[0]
    assert call["model"] == "gemini-3.8-flash"
    config = call["config"]
    assert config.response_mime_type == "application/json"
    enum_values = config.response_json_schema["properties"]["items"]["items"]["properties"][
        "category"
    ]["enum"]
    assert enum_values == default_category_config.allowed_categories


def test_handles_api_error_and_redacts_secret_key(
    default_category_config: CategoryConfig,
) -> None:
    preprocessed = preprocess_image(make_plastic_bottle_bytes())
    secret = "AIzaSySecretKeyLeakCheck123"
    api_err = APIError(
        429,
        {"error": {"code": 429, "message": f"Quota exceeded for key {secret}", "status": "RESOURCE_EXHAUSTED"}},
    )
    classifier = GeminiWasteClassifier(
        api_key=secret,
        client=FakeGenAIClient(api_err),
    )

    with pytest.raises(GeminiAPIError) as exc_info:
        classifier.analyze_image(preprocessed, default_category_config)
    assert exc_info.value.api_status_code == 429
    assert secret not in exc_info.value.message
    assert "[REDACTED]" in exc_info.value.message


def test_handles_timeout_and_network_errors(
    default_category_config: CategoryConfig,
) -> None:
    preprocessed = preprocess_image(make_plastic_bottle_bytes())

    timeout_classifier = GeminiWasteClassifier(
        api_key="test-key",
        timeout_ms=5000,
        client=FakeGenAIClient(httpx2.ReadTimeout("timed out")),
    )
    with pytest.raises(GeminiTimeoutError):
        timeout_classifier.analyze_image(preprocessed, default_category_config)

    net_classifier = GeminiWasteClassifier(
        api_key="test-key",
        client=FakeGenAIClient(httpx2.ConnectError("DNS lookup failed")),
    )
    with pytest.raises(GeminiNetworkError):
        net_classifier.analyze_image(preprocessed, default_category_config)


def test_handles_empty_ai_response(default_category_config: CategoryConfig) -> None:
    preprocessed = preprocess_image(make_plastic_bottle_bytes())

    for empty_val in ("", "   ", None):
        classifier = GeminiWasteClassifier(
            api_key="test-key",
            client=FakeGenAIClient(empty_val),
        )
        with pytest.raises(EmptyAIResponseError):
            classifier.analyze_image(preprocessed, default_category_config)


def test_falls_back_to_secondary_model_on_503_high_demand(
    default_category_config: CategoryConfig,
) -> None:
    preprocessed = preprocess_image(make_plastic_bottle_bytes())
    expected_json = json.dumps({"items": []})
    called_models: list[str] = []

    def outcome(*, model: str, **_kwargs: object) -> object:
        called_models.append(model)
        if model == "gemini-3.8-flash":
            raise APIError(
                503,
                {"error": {"code": 503, "message": "High demand", "status": "UNAVAILABLE"}},
            )
        from tests.conftest import FakeResponse

        return FakeResponse(expected_json)

    classifier = GeminiWasteClassifier(
        api_key="test-key",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.5-flash-lite",),
        client=FakeGenAIClient(outcome),
    )

    result = classifier.analyze_image(preprocessed, default_category_config)
    assert result == expected_json
    assert called_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
