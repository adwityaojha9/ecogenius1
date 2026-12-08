"""Configurable waste category loader and normalization helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from waste_classifier.exceptions import ConfigurationError

REQUIRED_CATEGORY_COUNT = 7


@dataclass(frozen=True)
class CategoryEntry:
    """Single configurable waste category definition with explicit recyclability policy."""

    name: str
    description: str = ""
    recyclable: bool | None = None


@dataclass(frozen=True)
class CategoryConfig:
    """Validated set of predefined waste categories plus an 'unknown' fallback."""

    categories: tuple[CategoryEntry, ...]
    fallback_category: str = "unknown"

    def __post_init__(self) -> None:
        if not self.fallback_category or not self.fallback_category.strip():
            raise ConfigurationError("fallback_category must be a non-empty string.")

    @property
    def category_names(self) -> list[str]:
        return [entry.name for entry in self.categories]

    @property
    def allowed_categories(self) -> list[str]:
        return [*self.category_names, self.fallback_category]

    def resolve_category(self, raw_category: str | None) -> str:
        """Normalize a category name to its configured canonical spelling or fallback."""
        if not raw_category or not isinstance(raw_category, str):
            return self.fallback_category

        cleaned = raw_category.strip()
        if not cleaned:
            return self.fallback_category

        lowered = cleaned.lower()
        if lowered == self.fallback_category.lower():
            return self.fallback_category

        for entry in self.categories:
            if entry.name.lower() == lowered:
                return entry.name

        return self.fallback_category

    def resolve_recyclability(self, category_name: str | None) -> bool | None:
        """Return explicit configured recyclability policy, or None when undetermined."""
        canonical = self.resolve_category(category_name)
        if canonical == self.fallback_category:
            return None
        for entry in self.categories:
            if entry.name == canonical:
                return entry.recyclable
        return None

    def format_for_prompt(self) -> str:
        """Render the configured categories into clear prompt guidance for Gemini."""
        lines: list[str] = []
        for idx, entry in enumerate(self.categories, start=1):
            if entry.description:
                lines.append(f"{idx}. {entry.name}: {entry.description}")
            else:
                lines.append(f"{idx}. {entry.name}")
        lines.append(
            f"- {self.fallback_category}: Use this if the waste item cannot be identified "
            "confidently or does not clearly fit any of the 7 categories above."
        )
        return "\n".join(lines)


def _parse_category_entry(raw_item: Any, index: int) -> CategoryEntry:
    if isinstance(raw_item, str):
        name = raw_item.strip()
        description = ""
        recyclable: bool | None = None
    elif isinstance(raw_item, dict):
        raw_name = raw_item.get("name")
        if not isinstance(raw_name, str):
            raise ConfigurationError(
                f"Category entry at index {index} must have a string 'name'."
            )
        name = raw_name.strip()
        raw_desc = raw_item.get("description", "")
        if raw_desc is None:
            raw_desc = ""
        if not isinstance(raw_desc, str):
            raise ConfigurationError(
                f"Category entry {name!r} has non-string 'description'."
            )
        description = raw_desc.strip()

        raw_recyclable = raw_item.get("recyclable", None)
        if raw_recyclable is not None and not isinstance(raw_recyclable, bool):
            raise ConfigurationError(
                f"Category entry {name!r} has invalid 'recyclable' policy: "
                "must be true, false, or null."
            )
        recyclable = raw_recyclable
    else:
        raise ConfigurationError(
            f"Category entry at index {index} must be a string or object with 'name'."
        )

    if not name:
        raise ConfigurationError(f"Category entry at index {index} has an empty name.")
    return CategoryEntry(name=name, description=description, recyclable=recyclable)


def load_categories_config(
    config_path: Path | str,
    *,
    expected_count: int = REQUIRED_CATEGORY_COUNT,
) -> CategoryConfig:
    """Load and validate the predefined waste categories from a JSON configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise ConfigurationError(
            f"Category configuration file not found: {path}",
            code="missing_category_config",
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Category configuration file {path} contains invalid JSON: {exc}",
            code="invalid_category_config",
        ) from exc

    if not isinstance(payload, dict):
        raise ConfigurationError(
            f"Category configuration in {path} must be a JSON object.",
            code="invalid_category_config",
        )

    raw_categories = payload.get("categories")
    if not isinstance(raw_categories, list):
        raise ConfigurationError(
            f"Category configuration in {path} must contain a 'categories' list.",
            code="invalid_category_config",
        )

    if len(raw_categories) != expected_count:
        raise ConfigurationError(
            f"Expected exactly {expected_count} configured categories in {path}, "
            f"found {len(raw_categories)}.",
            code="invalid_category_count",
        )

    fallback = payload.get("fallback_category", "unknown")
    if not isinstance(fallback, str) or not fallback.strip():
        raise ConfigurationError(
            "Category configuration 'fallback_category' must be a non-empty string.",
            code="invalid_category_config",
        )
    fallback = fallback.strip()

    entries: list[CategoryEntry] = []
    seen_lower: set[str] = set()
    for idx, raw_item in enumerate(raw_categories):
        entry = _parse_category_entry(raw_item, idx)
        lowered = entry.name.lower()
        if lowered in seen_lower:
            raise ConfigurationError(
                f"Duplicate category name {entry.name!r} in {path}.",
                code="duplicate_category",
            )
        if lowered == fallback.lower():
            raise ConfigurationError(
                f"Fallback category {fallback!r} cannot also appear in 'categories'.",
                code="invalid_category_config",
            )
        seen_lower.add(lowered)
        entries.append(entry)

    return CategoryConfig(categories=tuple(entries), fallback_category=fallback)
