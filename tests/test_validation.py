"""Tests for strict JSON output validation and box_2d pixel transformation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from waste_classifier.categories import CategoryConfig, load_categories_config
from waste_classifier.exceptions import EmptyAIResponseError, InvalidAIResponseError
from waste_classifier.validation import validate_and_transform_response


def test_valid_response_transforms_box_2d_to_bounded_pixels(
    sample_seven_categories_path: Path,
) -> None:
    category_config = load_categories_config(sample_seven_categories_path)
    cat1 = category_config.category_names[0]  # Slot_Alpha (recyclable=True)
    raw = json.dumps(
        {
            "items": [
                {
                    "label": "Plastic water bottle",
                    "description": "Clear 500ml PET bottle with blue cap",
                    "detection_confidence": 0.98,
                    "category": cat1,
                    "classification_confidence": 0.95,
                    "box_2d": [150, 100, 750, 500],
                }
            ]
        }
    )

    result = validate_and_transform_response(
        raw,
        image_width=1000,
        image_height=800,
        category_config=category_config,
    )

    assert len(result.items) == 1
    item = result.items[0]
    assert item.label == "Plastic water bottle"
    assert item.category == cat1
    assert item.confidence == 0.95
    assert item.recyclable is True
    assert item.bounding_box.x == 100
    assert item.bounding_box.y == 120
    assert item.bounding_box.width == 400
    assert item.bounding_box.height == 480


def test_low_confidence_and_unrecognized_category_become_unknown_with_null_recyclability(
    sample_seven_categories_path: Path,
) -> None:
    category_config = load_categories_config(sample_seven_categories_path)
    cat1 = category_config.category_names[0]
    cat4_undetermined = category_config.category_names[3]  # Slot_Delta (recyclable=None)
    raw = json.dumps(
        {
            "items": [
                {
                    "label": "Blurry crumpled wrapper",
                    "description": "Crushed foil-like wrapper",
                    "detection_confidence": 0.85,
                    "category": cat1,
                    "classification_confidence": 0.2,
                    "box_2d": [100, 100, 300, 300],
                },
                {
                    "label": "Mystery item",
                    "description": "Unidentified dark object",
                    "detection_confidence": 0.78,
                    "category": "InventedCategory",
                    "classification_confidence": 0.72,
                    "box_2d": [400, 400, 600, 600],
                },
                {
                    "label": "Mixed composite item",
                    "description": "Multi-material item",
                    "detection_confidence": 0.90,
                    "category": cat4_undetermined,
                    "classification_confidence": 0.88,
                    "box_2d": [650, 650, 850, 850],
                },
            ]
        }
    )

    result = validate_and_transform_response(
        raw,
        image_width=640,
        image_height=480,
        category_config=category_config,
        min_confidence=0.35,
    )

    assert result.items[0].category == "unknown"
    assert result.items[0].recyclable is None
    assert result.items[1].category == "unknown"
    assert result.items[1].recyclable is None
    assert result.items[2].category == cat4_undetermined
    assert result.items[2].recyclable is None


def test_boundary_rounding_stays_within_image_bounds(
    default_category_config: CategoryConfig,
) -> None:
    cat1 = default_category_config.category_names[0]
    raw = json.dumps(
        {
            "items": [
                {
                    "label": "Bottle near edge",
                    "description": "Bottle at image border",
                    "detection_confidence": 0.92,
                    "category": cat1,
                    "classification_confidence": 0.9,
                    "box_2d": [-2, 995, 1002, 1004],
                }
            ]
        }
    )

    result = validate_and_transform_response(
        raw,
        image_width=640,
        image_height=480,
        category_config=default_category_config,
    )
    box = result.items[0].bounding_box
    assert 0 <= box.x < 640
    assert 0 <= box.y < 480
    assert box.x + box.width <= 640
    assert box.y + box.height <= 480
    assert box.width >= 1 and box.height >= 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        "{not valid json",
        "[]",
        json.dumps({"wrong_key": []}),
        json.dumps(
            {
                "items": [
                    {
                        "label": "Bottle",
                        "description": "Clear bottle",
                        "detection_confidence": 0.9,
                        "category": "Category_1",
                        "classification_confidence": 1.5,  # > 1.0
                        "box_2d": [100, 100, 200, 200],
                    }
                ]
            }
        ),
        json.dumps(
            {
                "items": [
                    {
                        "label": "Bottle",
                        "description": "Clear bottle",
                        "detection_confidence": -0.2,  # < 0.0
                        "category": "Category_1",
                        "classification_confidence": 0.8,
                        "box_2d": [100, 100, 200, 200],
                    }
                ]
            }
        ),
        json.dumps(
            {
                "items": [
                    {
                        "label": "Bottle",
                        "description": "Clear bottle",
                        "detection_confidence": 0.9,
                        "category": "Category_1",
                        "classification_confidence": 0.8,
                        "box_2d": [500, 100, 400, 200],  # ymin > ymax
                    }
                ]
            }
        ),
        json.dumps(
            {
                "items": [
                    {
                        "label": "Bottle",
                        "description": "Clear bottle",
                        "detection_confidence": 0.9,
                        "category": "Category_1",
                        "classification_confidence": 0.8,
                        "box_2d": [100, 100, 5000, 200],  # far out of bounds
                    }
                ]
            }
        ),
        json.dumps(
            {
                "items": [
                    {
                        "label": "Bottle",
                        "category": "Category_1",  # missing description & confidences
                        "box_2d": [100, 100, 200, 200],
                    }
                ]
            }
        ),
    ],
)
def test_rejects_invalid_ai_json_and_schemas(
    bad_payload: str,
    default_category_config: CategoryConfig,
) -> None:
    with pytest.raises(InvalidAIResponseError):
        validate_and_transform_response(
            bad_payload,
            image_width=640,
            image_height=480,
            category_config=default_category_config,
        )


def test_rejects_empty_ai_response(default_category_config: CategoryConfig) -> None:
    with pytest.raises(EmptyAIResponseError):
        validate_and_transform_response(
            "   ",
            image_width=640,
            image_height=480,
            category_config=default_category_config,
        )
