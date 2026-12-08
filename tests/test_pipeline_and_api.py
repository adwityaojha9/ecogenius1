"""End-to-end tests covering all required classification scenarios and API inputs."""

from __future__ import annotations

import base64
import json

import httpx2
from fastapi.testclient import TestClient

from tests.conftest import (
    FakeGenAIClient,
    make_blurry_bytes,
    make_exif_oriented_jpeg,
    make_multiple_waste_bytes,
    make_no_waste_bytes,
    make_plastic_bottle_bytes,
)
from waste_classifier.app import create_app
from waste_classifier.categories import load_categories_config
from waste_classifier.config import Settings
from waste_classifier.gemini_client import GeminiWasteClassifier
from waste_classifier.pipeline import WasteClassificationPipeline


def _make_client_with_outcome(test_settings: Settings, outcome: object) -> TestClient:
    category_config = load_categories_config(test_settings.categories_config_path)
    classifier = GeminiWasteClassifier(
        api_key=test_settings.gemini_api_key,
        model=test_settings.gemini_model,
        timeout_ms=test_settings.gemini_timeout_ms,
        client=FakeGenAIClient(outcome),
    )
    pipeline = WasteClassificationPipeline(
        settings=test_settings,
        category_config=category_config,
        classifier=classifier,
    )
    app = create_app(pipeline=pipeline, settings=test_settings)
    return TestClient(app)


def test_case_1_one_plastic_bottle_multipart_and_base64(test_settings: Settings) -> None:
    cat1 = load_categories_config(test_settings.categories_config_path).category_names[0]
    ai_json = json.dumps(
        {
            "items": [
                {
                    "label": "Plastic water bottle",
                    "description": "Clear 500ml PET bottle with blue screw cap",
                    "detection_confidence": 0.98,
                    "category": cat1,
                    "classification_confidence": 0.95,
                    "box_2d": [100, 380, 850, 600],
                }
            ]
        }
    )
    client = _make_client_with_outcome(test_settings, ai_json)
    bottle_bytes = make_plastic_bottle_bytes(width=640, height=480)

    # 1. Multipart upload via /api/classify
    resp_multipart = client.post(
        "/api/classify",
        files={"file": ("bottle.jpg", bottle_bytes, "image/jpeg")},
    )
    assert resp_multipart.status_code == 200
    assert resp_multipart.headers.get("x-content-type-options") == "nosniff"
    assert resp_multipart.headers.get("cache-control") == "no-store"
    body = resp_multipart.json()
    assert list(body.keys()) == ["items"]
    assert len(body["items"]) == 1
    item = body["items"][0]
    assert item["label"] == "Plastic water bottle"
    assert item["category"] == cat1
    assert 0.0 <= item["confidence"] <= 1.0
    assert item["recyclable"] is True
    bbox = item["bounding_box"]
    assert 0 <= bbox["x"] < 640
    assert 0 <= bbox["y"] < 480
    assert bbox["x"] + bbox["width"] <= 640
    assert bbox["y"] + bbox["height"] <= 480

    # 2. Live camera Base64 Data URL JSON via /api/classify
    data_url = "data:image/jpeg;base64," + base64.b64encode(bottle_bytes).decode("ascii")
    resp_b64 = client.post("/api/classify", json={"image": data_url})
    assert resp_b64.status_code == 200
    assert resp_b64.json() == body

    # 3. Raw binary camera frame via /api/classify
    resp_raw = client.post(
        "/api/classify",
        content=bottle_bytes,
        headers={"Content-Type": "image/jpeg"},
    )
    assert resp_raw.status_code == 200
    assert resp_raw.json() == body


def test_case_2_multiple_waste_objects(test_settings: Settings) -> None:
    cats = load_categories_config(test_settings.categories_config_path).category_names
    ai_json = json.dumps(
        {
            "items": [
                {
                    "label": "Plastic water bottle",
                    "description": "Clear plastic bottle",
                    "detection_confidence": 0.96,
                    "category": cats[0],  # recyclable=True
                    "classification_confidence": 0.93,
                    "box_2d": [160, 75, 815, 250],
                },
                {
                    "label": "Aluminum soda can",
                    "description": "Red metallic beverage can",
                    "detection_confidence": 0.94,
                    "category": cats[1],  # recyclable=True
                    "classification_confidence": 0.89,
                    "box_2d": [385, 360, 815, 525],
                },
                {
                    "label": "Cardboard parcel box",
                    "description": "Brown corrugated cardboard box",
                    "detection_confidence": 0.95,
                    "category": cats[2],  # recyclable=False per test policy
                    "classification_confidence": 0.91,
                    "box_2d": [350, 610, 835, 925],
                },
            ]
        }
    )
    client = _make_client_with_outcome(test_settings, ai_json)
    multi_bytes = make_multiple_waste_bytes(width=800, height=600)

    resp = client.post("/api/classify", files={"file": ("multi.jpg", multi_bytes, "image/jpeg")})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 3
    assert items[0]["recyclable"] is True
    assert items[1]["recyclable"] is True
    assert items[2]["recyclable"] is False
    for item in items:
        assert item["category"] in cats
        assert 0.0 <= item["confidence"] <= 1.0
        box = item["bounding_box"]
        assert 0 <= box["x"] < 800 and 0 <= box["y"] < 600
        assert box["x"] + box["width"] <= 800
        assert box["y"] + box["height"] <= 600


def test_case_3_image_containing_no_waste(test_settings: Settings) -> None:
    client = _make_client_with_outcome(test_settings, json.dumps({"items": []}))
    no_waste_bytes = make_no_waste_bytes()

    resp = client.post("/api/classify", files={"file": ("table.jpg", no_waste_bytes, "image/jpeg")})
    assert resp.status_code == 200
    assert resp.json() == {"items": []}


def test_case_4_unclear_or_blurry_image(test_settings: Settings) -> None:
    client = _make_client_with_outcome(test_settings, json.dumps({"items": []}))
    blurry_bytes = make_blurry_bytes()

    resp = client.post("/api/classify", files={"file": ("blurry.jpg", blurry_bytes, "image/jpeg")})
    assert resp.status_code == 422
    err = resp.json()["error"]
    assert err["code"] == "unclear_image"


def test_unknown_object_returns_unknown_and_null_recyclability(
    test_settings: Settings,
) -> None:
    cat1 = load_categories_config(test_settings.categories_config_path).category_names[0]
    ai_json = json.dumps(
        {
            "items": [
                {
                    "label": "Obscured crushed scrap",
                    "description": "Indistinct crushed debris",
                    "detection_confidence": 0.72,
                    "category": cat1,
                    "classification_confidence": 0.22,
                    "box_2d": [200, 200, 600, 600],
                },
                {
                    "label": "Unrecognized gadget part",
                    "description": "Opaque unknown component",
                    "detection_confidence": 0.85,
                    "category": "unknown",
                    "classification_confidence": 0.45,
                    "box_2d": [100, 650, 400, 900],
                },
            ]
        }
    )
    client = _make_client_with_outcome(test_settings, ai_json)
    resp = client.post(
        "/classify",
        files={"file": ("unclear.jpg", make_plastic_bottle_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 2
    assert items[0]["category"] == "unknown"
    assert items[0]["recyclable"] is None
    assert items[1]["category"] == "unknown"
    assert items[1]["recyclable"] is None


def test_case_5_unsupported_image_format(test_settings: Settings) -> None:
    client = _make_client_with_outcome(test_settings, json.dumps({"items": []}))

    resp = client.post(
        "/api/classify",
        files={"file": ("fake.jpg", b"NOT A REAL JPEG FILE", "image/jpeg")},
    )
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "unsupported_image_format"


def test_processed_dimensions_used_for_pixel_coordinates(
    test_settings: Settings,
) -> None:
    cat1 = load_categories_config(test_settings.categories_config_path).category_names[0]
    ai_json = json.dumps(
        {
            "items": [
                {
                    "label": "Plastic water bottle",
                    "description": "Large image bottle",
                    "detection_confidence": 0.95,
                    "category": cat1,
                    "classification_confidence": 0.9,
                    "box_2d": [250, 250, 750, 750],
                }
            ]
        }
    )
    small_dim_settings = Settings(
        gemini_api_key=test_settings.gemini_api_key,
        gemini_model=test_settings.gemini_model,
        categories_config_path=test_settings.categories_config_path,
        max_image_bytes=test_settings.max_image_bytes,
        max_image_dimension=500,
    )
    client = _make_client_with_outcome(small_dim_settings, ai_json)
    # Raw 2000x1000 -> downscaled processed image is 500x250
    large_bytes = make_plastic_bottle_bytes(width=2000, height=1000)

    resp = client.post("/classify", files={"file": ("large.jpg", large_bytes, "image/jpeg")})
    assert resp.status_code == 200
    bbox = resp.json()["items"][0]["bounding_box"]
    assert bbox["x"] == 125  # 0.25 * 500
    assert bbox["y"] == 62 or bbox["y"] == 63  # round(0.25 * 250)
    assert bbox["x"] + bbox["width"] <= 500
    assert bbox["y"] + bbox["height"] <= 250


def test_exif_rotation_aligns_bounding_box_to_oriented_dimensions(
    test_settings: Settings,
) -> None:
    cat1 = load_categories_config(test_settings.categories_config_path).category_names[0]
    ai_json = json.dumps(
        {
            "items": [
                {
                    "label": "Plastic water bottle",
                    "description": "Oriented bottle",
                    "detection_confidence": 0.95,
                    "category": cat1,
                    "classification_confidence": 0.9,
                    "box_2d": [250, 250, 750, 750],
                }
            ]
        }
    )
    client = _make_client_with_outcome(test_settings, ai_json)
    exif_bytes = make_exif_oriented_jpeg(orientation=6)  # 600x400 raw -> 400x600 processed

    resp = client.post("/classify", files={"file": ("mobile.jpg", exif_bytes, "image/jpeg")})
    assert resp.status_code == 200
    bbox = resp.json()["items"][0]["bounding_box"]
    assert bbox["x"] == 100  # 0.25 * 400
    assert bbox["y"] == 150  # 0.25 * 600
    assert bbox["width"] == 200
    assert bbox["height"] == 300


def test_error_responses_for_missing_key_timeout_and_invalid_json(
    test_settings: Settings,
) -> None:
    bottle_bytes = make_plastic_bottle_bytes()

    no_key_settings = Settings(
        gemini_api_key=None,
        gemini_model=test_settings.gemini_model,
        categories_config_path=test_settings.categories_config_path,
    )
    no_key_app = create_app(settings=no_key_settings)
    no_key_client = TestClient(no_key_app)
    health_resp = no_key_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["api_key_configured"] is False
    assert "gemini_api_key" not in json.dumps(health_resp.json()).lower()

    missing_key_resp = no_key_client.post(
        "/classify",
        files={"file": ("bottle.jpg", bottle_bytes, "image/jpeg")},
    )
    assert missing_key_resp.status_code == 500
    assert missing_key_resp.json()["error"]["code"] == "missing_api_key"

    timeout_client = _make_client_with_outcome(test_settings, httpx2.ReadTimeout("timeout"))
    timeout_resp = timeout_client.post(
        "/classify",
        files={"file": ("bottle.jpg", bottle_bytes, "image/jpeg")},
    )
    assert timeout_resp.status_code == 504
    assert timeout_resp.json()["error"]["code"] == "gemini_timeout"

    bad_json_client = _make_client_with_outcome(test_settings, "{broken json")
    bad_json_resp = bad_json_client.post(
        "/classify",
        files={"file": ("bottle.jpg", bottle_bytes, "image/jpeg")},
    )
    assert bad_json_resp.status_code == 502
    assert bad_json_resp.json()["error"]["code"] == "invalid_ai_response"


def test_health_categories_and_static_ui(test_settings: Settings) -> None:
    client = _make_client_with_outcome(test_settings, json.dumps({"items": []}))

    home = client.get("/")
    assert home.status_code == 200
    assert "AI Waste Classification" in home.text
    assert "/api/classify" in home.text
    assert test_settings.gemini_api_key not in home.text

    cats = client.get("/api/categories")
    assert cats.status_code == 200
    data = cats.json()
    assert len(data["categories"]) == 7
    assert data["fallback_category"] == "unknown"
    assert "recyclable" in data["categories"][0]

    api_health = client.get("/api/health")
    assert api_health.status_code == 200
    assert api_health.json()["status"] == "ok"


def test_unexpected_internal_error_is_sanitized(test_settings: Settings) -> None:
    class ExplodingPipeline(WasteClassificationPipeline):
        def classify(self, source: object) -> object:
            raise RuntimeError("sensitive internal trace with /secret/path")

    category_config = load_categories_config(test_settings.categories_config_path)
    app = create_app(
        pipeline=ExplodingPipeline(
            settings=test_settings,
            category_config=category_config,
            classifier=GeminiWasteClassifier(api_key="dummy", client=FakeGenAIClient("{}")),
        ),
        settings=test_settings,
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/classify",
        files={"file": ("bottle.jpg", make_plastic_bottle_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "internal_server_error"
    assert "/secret/path" not in json.dumps(body)
