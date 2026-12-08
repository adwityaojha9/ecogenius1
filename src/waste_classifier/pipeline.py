"""End-to-end orchestration connecting preprocessing, Gemini Vision, and validation."""

from __future__ import annotations

from waste_classifier.categories import CategoryConfig, load_categories_config
from waste_classifier.config import Settings, load_settings
from waste_classifier.gemini_client import GeminiWasteClassifier
from waste_classifier.preprocessing import ImageSource, preprocess_image
from waste_classifier.schemas import ClassificationResponse
from waste_classifier.validation import validate_and_transform_response


class WasteClassificationPipeline:
    """Coordinates image preprocessing, Gemini classification, and output validation."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        category_config: CategoryConfig | None = None,
        classifier: GeminiWasteClassifier | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.category_config = category_config or load_categories_config(
            self.settings.categories_config_path
        )
        self.classifier = classifier or GeminiWasteClassifier(
            api_key=self.settings.gemini_api_key,
            model=self.settings.gemini_model,
            fallback_models=self.settings.gemini_fallback_models,
            timeout_ms=self.settings.gemini_timeout_ms,
        )

    def classify(self, source: ImageSource) -> ClassificationResponse:
        """Process an image source and return strict, validated waste classification JSON."""
        preprocessed = preprocess_image(
            source,
            max_bytes=self.settings.max_image_bytes,
            max_dimension=self.settings.max_image_dimension,
            jpeg_quality=self.settings.jpeg_quality,
            blur_threshold=self.settings.blur_threshold,
            blank_std_threshold=self.settings.blank_std_threshold,
            enable_clahe=self.settings.enable_clahe,
        )

        raw_response = self.classifier.analyze_image(preprocessed, self.category_config)

        return validate_and_transform_response(
            raw_response,
            image_width=preprocessed.processed_width,
            image_height=preprocessed.processed_height,
            category_config=self.category_config,
            min_confidence=self.settings.min_confidence_for_category,
        )


def classify_waste_image(
    source: ImageSource,
    *,
    settings: Settings | None = None,
    category_config: CategoryConfig | None = None,
    classifier: GeminiWasteClassifier | None = None,
) -> ClassificationResponse:
    """Convenience function to classify a single image source."""
    pipeline = WasteClassificationPipeline(
        settings=settings,
        category_config=category_config,
        classifier=classifier,
    )
    return pipeline.classify(source)
