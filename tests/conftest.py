"""Shared test fixtures and synthetic waste image generators."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from waste_classifier.categories import CategoryConfig, load_categories_config
from waste_classifier.config import PROJECT_ROOT, Settings


def make_plastic_bottle_bytes(width: int = 640, height: int = 480) -> bytes:
    """Create a realistic sharp synthetic image containing one plastic water bottle."""
    img = Image.new("RGB", (width, height), (235, 232, 224))
    draw = ImageDraw.Draw(img)

    # Subtle textured table surface for realistic background edges
    for y in range(int(height * 0.55), height, 18):
        draw.line([(0, y), (width, y)], fill=(210, 202, 190), width=2)

    # Bottle body, neck, cap, and label band centered in frame
    bx1, by1, bx2, by2 = int(width * 0.38), int(height * 0.22), int(width * 0.60), int(height * 0.85)
    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=24, fill=(175, 220, 245), outline=(40, 95, 130), width=4)
    # Neck & cap
    nx1, nx2 = int(width * 0.45), int(width * 0.53)
    draw.rectangle([nx1, int(height * 0.14), nx2, by1], fill=(160, 210, 240), outline=(40, 95, 130), width=3)
    draw.rectangle([nx1 - 4, int(height * 0.10), nx2 + 4, int(height * 0.15)], fill=(25, 110, 200), outline=(15, 55, 110), width=3)
    # Bottle label
    draw.rectangle([bx1 + 4, int(height * 0.45), bx2 - 4, int(height * 0.62)], fill=(250, 250, 255), outline=(25, 110, 200), width=3)
    draw.text((bx1 + 20, int(height * 0.51)), "WATER 500ml", fill=(15, 55, 120))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_multiple_waste_bytes(width: int = 800, height: int = 600) -> bytes:
    """Create a sharp synthetic image containing three distinct waste items."""
    img = Image.new("RGB", (width, height), (228, 225, 218))
    draw = ImageDraw.Draw(img)

    for x in range(0, width, 40):
        draw.line([(x, int(height * 0.65)), (x, height)], fill=(205, 198, 188), width=2)

    # 1) Left: Plastic bottle
    draw.rounded_rectangle([60, 140, 200, 490], radius=20, fill=(170, 215, 240), outline=(35, 85, 120), width=4)
    draw.rectangle([105, 95, 155, 140], fill=(30, 105, 190), outline=(15, 55, 100), width=3)
    draw.rectangle([64, 260, 196, 350], fill=(245, 248, 255), outline=(30, 105, 190), width=3)

    # 2) Middle: Aluminum beverage can
    draw.rounded_rectangle([290, 240, 420, 490], radius=14, fill=(210, 45, 45), outline=(90, 20, 20), width=4)
    draw.rectangle([295, 232, 415, 248], fill=(200, 205, 212), outline=(80, 85, 90), width=3)
    draw.text((322, 345), "SODA", fill=(255, 255, 255))

    # 3) Right: Cardboard box
    draw.rectangle([490, 210, 740, 500], fill=(185, 140, 95), outline=(95, 65, 35), width=4)
    draw.rectangle([590, 210, 640, 320], fill=(215, 195, 145), outline=(120, 100, 60), width=2)
    draw.text((535, 355), "PARCEL BOX", fill=(65, 40, 20))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_no_waste_bytes(width: int = 640, height: int = 480) -> bytes:
    """Create a crisp empty wooden table / tiled surface with zero waste objects."""
    rng = np.random.default_rng(42)
    base = np.full((height, width, 3), (185, 145, 105), dtype=np.uint8)
    # Add crisp wood-grain texture & plank lines so sharpness is high yet no waste exists
    grain = rng.integers(-18, 19, size=(height, width, 1), dtype=np.int16)
    textured = np.clip(base.astype(np.int16) + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(textured, mode="RGB")
    draw = ImageDraw.Draw(img)
    for y in range(60, height, 80):
        draw.line([(0, y), (width, y)], fill=(110, 75, 45), width=3)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_blurry_bytes(width: int = 640, height: int = 480) -> bytes:
    """Create a heavily out-of-focus blurry image."""
    sharp_bytes = make_plastic_bottle_bytes(width=width, height=height)
    arr = np.frombuffer(sharp_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    blurred = cv2.GaussianBlur(bgr, (51, 51), 16.0)
    ok, encoded = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return encoded.tobytes()


def make_blank_bytes(width: int = 640, height: int = 480) -> bytes:
    """Create a solid blank/uniform image."""
    img = Image.new("RGB", (width, height), (20, 20, 20))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_exif_oriented_jpeg(orientation: int = 6) -> bytes:
    """Create a JPEG with EXIF Orientation tag (e.g. 6 = 90 deg CW needed on display).

    Raw pixel buffer is 600x400; after EXIF transpose with orientation=6,
    display dimensions become 400x600.
    """
    raw_bytes = make_plastic_bottle_bytes(width=600, height=400)
    img = Image.open(BytesIO(raw_bytes))
    exif = img.getexif()
    exif[274] = orientation  # 0x0112 Orientation tag
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=92)
    return buf.getvalue()


def make_transparent_png_bytes(width: int = 400, height: int = 400) -> bytes:
    """Create a sharp RGBA PNG image with transparent background."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 60, 300, 340], fill=(35, 145, 220, 220), outline=(15, 50, 90, 255), width=5)
    draw.text((140, 180), "BOTTLE", fill=(255, 255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_dark_shadowy_bytes(width: int = 640, height: int = 480) -> bytes:
    """Create a sharp but severely underexposed/shadowy image for CLAHE testing."""
    sharp_bytes = make_plastic_bottle_bytes(width=width, height=height)
    arr = np.frombuffer(sharp_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    dark_bgr = np.clip(bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", dark_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return encoded.tobytes()


@pytest.fixture
def default_category_config() -> CategoryConfig:
    return load_categories_config(PROJECT_ROOT / "config" / "categories.json")


@pytest.fixture
def sample_seven_categories_path(tmp_path: Path) -> Path:
    cfg = {
        "fallback_category": "unknown",
        "categories": [
            {"name": "Slot_Alpha", "description": "Test category 1", "recyclable": True},
            {"name": "Slot_Beta", "description": "Test category 2", "recyclable": True},
            {"name": "Slot_Gamma", "description": "Test category 3", "recyclable": False},
            {"name": "Slot_Delta", "description": "Test category 4", "recyclable": None},
            {"name": "Slot_Epsilon", "description": "Test category 5", "recyclable": True},
            {"name": "Slot_Zeta", "description": "Test category 6", "recyclable": False},
            {"name": "Slot_Eta", "description": "Test category 7", "recyclable": None},
        ],
    }
    path = tmp_path / "custom_categories.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


@pytest.fixture
def test_settings(sample_seven_categories_path: Path) -> Settings:
    return Settings(
        gemini_api_key="test-fake-key-12345",
        gemini_model="gemini-3.8-flash",
        categories_config_path=sample_seven_categories_path,
        max_image_bytes=2 * 1024 * 1024,
        max_image_dimension=1280,
        jpeg_quality=90,
        blur_threshold=25.0,
        blank_std_threshold=5.0,
        enable_clahe=True,
        gemini_timeout_ms=10_000,
        min_confidence_for_category=0.35,
    )


class FakeResponse:
    """Minimal mock mimicking google-genai GenerateContentResponse."""

    def __init__(self, text: str | None) -> None:
        self.text = text


class FakeModelsNamespace:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        if callable(self.outcome):
            return self.outcome(**kwargs)
        return FakeResponse(self.outcome)


class FakeGenAIClient:
    def __init__(self, outcome: Any) -> None:
        self.models = FakeModelsNamespace(outcome)
