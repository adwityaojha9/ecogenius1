"""Optional live Gemini Vision API smoke test.

Skipped unless RUN_LIVE_GEMINI_TESTS=1 and a real GEMINI_API_KEY is configured.
"""

from __future__ import annotations

import os

import pytest

from tests.conftest import make_plastic_bottle_bytes
from waste_classifier.config import load_settings
from waste_classifier.pipeline import WasteClassificationPipeline


@pytest.mark.live
def test_live_gemini_vision_classification() -> None:
    if os.getenv("RUN_LIVE_GEMINI_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_GEMINI_TESTS=1 to run live Gemini Vision API tests.")

    settings = load_settings()
    if not settings.has_api_key:
        pytest.skip("GEMINI_API_KEY is not configured in .env or environment.")

    pipeline = WasteClassificationPipeline(settings=settings)
    result = pipeline.classify(make_plastic_bottle_bytes())
    assert isinstance(result.items, list)
    for item in result.items:
        assert item.category in pipeline.category_config.allowed_categories
        assert 0.0 <= item.confidence <= 1.0
