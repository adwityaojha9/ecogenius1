"""AI-powered multi-object waste classification package."""

from waste_classifier.categories import CategoryConfig, CategoryEntry, load_categories_config
from waste_classifier.config import Settings, load_settings
from waste_classifier.schemas import BoundingBox, ClassificationResponse, WasteItem

__all__ = [
    "BoundingBox",
    "CategoryConfig",
    "CategoryEntry",
    "ClassificationResponse",
    "Settings",
    "WasteItem",
    "load_categories_config",
    "load_settings",
]
