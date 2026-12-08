"""Application configuration loaded securely from .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from waste_classifier.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PLACEHOLDER_API_KEYS = {"", "your_gemini_api_key_here", "replace_me", "changeme"}


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"Invalid boolean setting value: {raw!r}")


def _parse_int(name: str, raw: str | None, default: int, *, minimum: int = 1) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Configuration {name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigurationError(f"Configuration {name} must be >= {minimum}, got {value}.")
    return value


def _parse_float(
    name: str,
    raw: str | None,
    default: float,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Configuration {name} must be a number, got {raw!r}.") from exc
    if value < minimum or (maximum is not None and value > maximum):
        raise ConfigurationError(f"Configuration {name} out of range: {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the waste classification service."""

    gemini_api_key: str | None = field(repr=False)
    gemini_model: str
    categories_config_path: Path
    gemini_fallback_models: tuple[str, ...] = ()
    max_image_bytes: int = 10 * 1024 * 1024
    max_image_dimension: int = 1280
    jpeg_quality: int = 90
    blur_threshold: float = 25.0
    blank_std_threshold: float = 5.0
    enable_clahe: bool = True
    gemini_timeout_ms: int = 30_000
    min_confidence_for_category: float = 0.35

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key)

    def to_safe_dict(self) -> dict[str, object]:
        """Return non-sensitive settings safe for health checks or diagnostics."""
        return {
            "has_api_key": self.has_api_key,
            "gemini_model": self.gemini_model,
            "gemini_fallback_models": list(self.gemini_fallback_models),
            "categories_config_path": str(self.categories_config_path),
            "max_image_bytes": self.max_image_bytes,
            "max_image_dimension": self.max_image_dimension,
            "jpeg_quality": self.jpeg_quality,
            "blur_threshold": self.blur_threshold,
            "blank_std_threshold": self.blank_std_threshold,
            "enable_clahe": self.enable_clahe,
            "gemini_timeout_ms": self.gemini_timeout_ms,
            "min_confidence_for_category": self.min_confidence_for_category,
        }


def load_settings(
    env_file: Path | str | None = None,
    *,
    project_root: Path | None = None,
) -> Settings:
    """Load application settings from `.env` (if present) and process environment variables."""
    root = project_root or PROJECT_ROOT
    dotenv_path = Path(env_file) if env_file is not None else root / ".env"
    if dotenv_path.is_file():
        if os.environ.get("GEMINI_API_KEY", "").strip() == "":
            os.environ.pop("GEMINI_API_KEY", None)
        load_dotenv(dotenv_path=dotenv_path, override=False)

    raw_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_key = None if raw_key.lower() in _PLACEHOLDER_API_KEYS else raw_key

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "")
    fallback_models = tuple(
        item.strip()
        for item in raw_fallbacks.split(",")
        if item.strip() and item.strip() != model
    )

    raw_cat_path = os.getenv("CATEGORIES_CONFIG_PATH", "config/categories.json").strip()
    cat_path = Path(raw_cat_path)
    if not cat_path.is_absolute():
        cat_path = (root / cat_path).resolve()

    jpeg_quality = _parse_int("JPEG_QUALITY", os.getenv("JPEG_QUALITY"), 90, minimum=1)
    if jpeg_quality > 100:
        raise ConfigurationError(f"JPEG_QUALITY must be <= 100, got {jpeg_quality}.")

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
        gemini_fallback_models=fallback_models,
        categories_config_path=cat_path,
        max_image_bytes=_parse_int(
            "MAX_IMAGE_BYTES", os.getenv("MAX_IMAGE_BYTES"), 10 * 1024 * 1024, minimum=1024
        ),
        max_image_dimension=_parse_int(
            "MAX_IMAGE_DIMENSION", os.getenv("MAX_IMAGE_DIMENSION"), 1280, minimum=64
        ),
        jpeg_quality=jpeg_quality,
        blur_threshold=_parse_float(
            "BLUR_THRESHOLD", os.getenv("BLUR_THRESHOLD"), 25.0, minimum=0.0
        ),
        blank_std_threshold=_parse_float(
            "BLANK_STD_THRESHOLD", os.getenv("BLANK_STD_THRESHOLD"), 5.0, minimum=0.0
        ),
        enable_clahe=_parse_bool(os.getenv("ENABLE_CLAHE"), True),
        gemini_timeout_ms=_parse_int(
            "GEMINI_TIMEOUT_MS", os.getenv("GEMINI_TIMEOUT_MS"), 30_000, minimum=1000
        ),
        min_confidence_for_category=_parse_float(
            "MIN_CONFIDENCE_FOR_CATEGORY",
            os.getenv("MIN_CONFIDENCE_FOR_CATEGORY"),
            0.35,
            minimum=0.0,
            maximum=1.0,
        ),
    )
