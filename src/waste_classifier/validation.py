"""Strict JSON parsing, category normalization, and bounding-box validation."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from waste_classifier.categories import CategoryConfig
from waste_classifier.exceptions import EmptyAIResponseError, InvalidAIResponseError
from waste_classifier.schemas import (
    BoundingBox,
    ClassificationResponse,
    GeminiDetectionPayload,
    WasteItem,
)

_MIN_NORMALIZED_COORD = -10.0
_MAX_NORMALIZED_COORD = 1010.0


def _convert_box_2d_to_pixels(
    box_2d: list[float],
    *,
    image_width: int,
    image_height: int,
) -> BoundingBox:
    if image_width < 1 or image_height < 1:
        raise ValueError(f"Invalid target image dimensions: {image_width}x{image_height}.")

    ymin, xmin, ymax, xmax = box_2d
    for val in (ymin, xmin, ymax, xmax):
        if val < _MIN_NORMALIZED_COORD or val > _MAX_NORMALIZED_COORD:
            raise InvalidAIResponseError(
                f"Bounding box coordinate {val} is out of valid 0-1000 normalized range."
            )

    clamped_ymin = max(0.0, min(1000.0, ymin))
    clamped_xmin = max(0.0, min(1000.0, xmin))
    clamped_ymax = max(0.0, min(1000.0, ymax))
    clamped_xmax = max(0.0, min(1000.0, xmax))

    if clamped_ymin >= clamped_ymax or clamped_xmin >= clamped_xmax:
        raise InvalidAIResponseError(
            f"Invalid bounding box geometry in box_2d={box_2d}: "
            "requires ymin < ymax and xmin < xmax."
        )

    x1 = int(round((clamped_xmin / 1000.0) * image_width))
    y1 = int(round((clamped_ymin / 1000.0) * image_height))
    x2 = int(round((clamped_xmax / 1000.0) * image_width))
    y2 = int(round((clamped_ymax / 1000.0) * image_height))

    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(x1 + 1, min(x2, image_width))
    y2 = max(y1 + 1, min(y2, image_height))

    return BoundingBox(
        x=x1,
        y=y1,
        width=x2 - x1,
        height=y2 - y1,
    )


def validate_and_transform_response(
    raw_response: str | dict[str, Any] | GeminiDetectionPayload,
    *,
    image_width: int,
    image_height: int,
    category_config: CategoryConfig,
    min_confidence: float = 0.35,
    min_detection_confidence: float = 0.35,
) -> ClassificationResponse:
    """Validate raw Gemini Vision JSON output and map normalized box_2d to pixel coordinates."""
    if isinstance(raw_response, GeminiDetectionPayload):
        payload = raw_response
    else:
        if isinstance(raw_response, str):
            text = raw_response.strip()
            if not text:
                raise EmptyAIResponseError()
            try:
                parsed: Any = json.loads(text)
            except json.JSONDecodeError as exc:
                raise InvalidAIResponseError(
                    f"Gemini returned invalid JSON: {exc}"
                ) from exc
        elif isinstance(raw_response, dict):
            parsed = raw_response
        else:
            raise InvalidAIResponseError(
                f"Unexpected AI response type: {type(raw_response).__name__}."
            )

        if not isinstance(parsed, dict):
            raise InvalidAIResponseError("Gemini JSON response must be a JSON object.")

        try:
            payload = GeminiDetectionPayload.model_validate(parsed)
        except ValidationError as exc:
            raise InvalidAIResponseError(
                f"Gemini response failed schema validation: {exc}"
            ) from exc

    validated_items: list[WasteItem] = []
    for raw_item in payload.items:
        bbox = _convert_box_2d_to_pixels(
            raw_item.box_2d,
            image_width=image_width,
            image_height=image_height,
        )

        confidence = round(float(raw_item.classification_confidence), 4)
        category = category_config.resolve_category(raw_item.category)

        if (
            raw_item.detection_confidence < min_detection_confidence
            or confidence < min_confidence
        ):
            category = category_config.fallback_category

        recyclable = category_config.resolve_recyclability(category)

        validated_items.append(
            WasteItem(
                label=raw_item.label,
                category=category,
                confidence=confidence,
                recyclable=recyclable,
                bounding_box=bbox,
            )
        )

    try:
        return ClassificationResponse.model_validate({"items": validated_items})
    except ValidationError as exc:
        raise InvalidAIResponseError(
            f"Final classification payload validation failed: {exc}"
        ) from exc
