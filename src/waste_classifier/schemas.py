"""Pydantic schemas for strict waste classification outputs and raw Gemini responses."""

from __future__ import annotations

import math
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BoundingBox(BaseModel):
    """Pixel-space bounding box aligned to the EXIF-corrected image dimensions."""

    model_config = ConfigDict(extra="forbid")

    x: int = Field(..., ge=0, description="Left edge pixel coordinate (0-based).")
    y: int = Field(..., ge=0, description="Top edge pixel coordinate (0-based).")
    width: int = Field(..., ge=1, description="Bounding box width in pixels.")
    height: int = Field(..., ge=1, description="Bounding box height in pixels.")


class WasteItem(BaseModel):
    """Validated classification output for a single detected waste object."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., min_length=1, description="Human-readable object description.")
    category: str = Field(
        ...,
        min_length=1,
        description="One of the 7 configured categories or 'unknown'.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Classification confidence score between 0.0 and 1.0.",
    )
    recyclable: bool | None = Field(
        ...,
        description="Explicit recyclability policy result, or null when undetermined.",
    )
    bounding_box: BoundingBox


class ClassificationResponse(BaseModel):
    """Strict top-level API response payload."""

    model_config = ConfigDict(extra="forbid")

    items: list[WasteItem] = Field(default_factory=list)


class GeminiDetectedItem(BaseModel):
    """Intermediate schema validated directly from Gemini Vision structured output."""

    model_config = ConfigDict(extra="ignore")

    label: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    detection_confidence: float
    category: str = Field(..., min_length=1)
    classification_confidence: float
    box_2d: Annotated[list[float], Field(min_length=4, max_length=4)]

    @field_validator("label", "description", "category", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Expected string field.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("String field cannot be empty.")
        return cleaned

    @field_validator("detection_confidence", "classification_confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Confidence must be a numeric float between 0 and 1.")
        number = float(value)
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(f"Confidence must be within [0.0, 1.0], got {number!r}.")
        return number

    @field_validator("box_2d", mode="before")
    @classmethod
    def _validate_box_coords(cls, value: Any) -> list[float]:
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError("box_2d must be a 4-element list [ymin, xmin, ymax, xmax].")
        coords: list[float] = []
        for coord in value:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise ValueError(f"box_2d coordinate must be numeric, got {coord!r}.")
            num = float(coord)
            if not math.isfinite(num):
                raise ValueError("box_2d coordinate must be finite.")
            coords.append(num)
        return coords


class GeminiDetectionPayload(BaseModel):
    """Top-level payload returned by Gemini Vision structured output."""

    model_config = ConfigDict(extra="ignore")

    items: list[GeminiDetectedItem]


def build_gemini_response_schema(allowed_categories: list[str]) -> dict[str, Any]:
    """Build a JSON Schema compatible with Google Gen AI structured output config."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "description": (
                    "List of distinct waste objects detected in the image. "
                    "Return an empty array if no waste objects are visible."
                ),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "label": {
                            "type": "string",
                            "description": "Concise descriptive name of the detected waste item.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Brief visual description of the object's material and condition.",
                        },
                        "detection_confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Confidence (0.0 to 1.0) that a physical waste object is present here.",
                        },
                        "category": {
                            "type": "string",
                            "enum": allowed_categories,
                            "description": (
                                "Exact matching category from the configured list, "
                                "or 'unknown' if uncertain or unsupported."
                            ),
                        },
                        "classification_confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Confidence (0.0 to 1.0) that the object belongs to the chosen category.",
                        },
                        "box_2d": {
                            "type": "array",
                            "description": (
                                "2D bounding box formatted as [ymin, xmin, ymax, xmax] "
                                "normalized to integers on a 0-1000 scale."
                            ),
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 1000,
                            },
                            "minItems": 4,
                            "maxItems": 4,
                        },
                    },
                    "required": [
                        "label",
                        "description",
                        "detection_confidence",
                        "category",
                        "classification_confidence",
                        "box_2d",
                    ],
                },
            }
        },
        "required": ["items"],
    }
