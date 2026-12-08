"""Google Gemini Vision API integration using the official google-genai Python SDK."""

from __future__ import annotations

from typing import Any

import httpx
import httpx2
import requests
from google import genai
from google.genai import types
from google.genai.errors import APIError

from waste_classifier.categories import CategoryConfig
from waste_classifier.exceptions import (
    EmptyAIResponseError,
    GeminiAPIError,
    GeminiNetworkError,
    GeminiTimeoutError,
    MissingAPIKeyError,
)
from waste_classifier.preprocessing import PreprocessedImage
from waste_classifier.schemas import build_gemini_response_schema

_SYSTEM_INSTRUCTION = (
    "You are an expert computer-vision waste sorting and recycling classifier. "
    "Detect distinct physical waste objects visible in the image and classify each item "
    "strictly into one of the configured categories or 'unknown'. "
    "Never hallucinate or invent objects that are not clearly visible. "
    "Never force an unsupported or ambiguous object into another category; mark it as 'unknown'. "
    "Keep detection_confidence (whether an object is present) conceptually separate from "
    "classification_confidence (certainty about which category it belongs to). "
    "If the image contains no waste objects, return an empty items array."
)


def _build_user_prompt(category_config: CategoryConfig) -> str:
    return (
        "Inspect the attached image for waste items.\n\n"
        "Allowed categories:\n"
        f"{category_config.format_for_prompt()}\n\n"
        "Instructions:\n"
        "1. Identify each distinct waste item visible in the image (supports multiple objects).\n"
        "2. Set 'label' to a brief, accurate object name (e.g., 'Plastic water bottle').\n"
        "3. Set 'description' to a short visual description of the object's material and state.\n"
        "4. Set 'detection_confidence' (0.0 to 1.0) for how certain you are a waste object is there.\n"
        "5. Set 'category' to one exact value from the allowed categories above, or "
        f"'{category_config.fallback_category}' if uncertain or unsupported.\n"
        "6. Set 'classification_confidence' (0.0 to 1.0) for how certain you are of the category.\n"
        "7. Set 'box_2d' to [ymin, xmin, ymax, xmax] normalized as integers from 0 to 1000.\n"
        "8. If no waste items are present in the image, return {\"items\": []}."
    )


def _sanitize_message(message: str, api_key: str | None) -> str:
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


class GeminiWasteClassifier:
    """Thin, testable wrapper over Google Gen AI SDK for structured waste detection."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-3.5-flash-lite",
        fallback_models: tuple[str, ...] = (),
        timeout_ms: int = 30_000,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip() if isinstance(api_key, str) else None
        self.model = model
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        self.timeout_ms = timeout_ms
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise MissingAPIKeyError()
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )
        return self._client

    def analyze_image(
        self,
        preprocessed: PreprocessedImage,
        category_config: CategoryConfig,
    ) -> str:
        """Send preprocessed image bytes to Gemini Vision and return raw JSON text."""
        client = self._get_client()
        prompt = _build_user_prompt(category_config)
        response_schema = build_gemini_response_schema(category_config.allowed_categories)

        config = types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.1,
            response_mime_type="application/json",
            response_json_schema=response_schema,
        )
        contents = [
            prompt,
            types.Part.from_bytes(
                data=preprocessed.image_bytes,
                mime_type=preprocessed.mime_type,
            ),
        ]

        candidate_models = [self.model, *self.fallback_models]
        response: Any = None
        last_error: Exception | None = None

        for idx, model_name in enumerate(candidate_models):
            has_next = idx < len(candidate_models) - 1
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                break
            except APIError as exc:
                detail = _sanitize_message(exc.message or str(exc), self._api_key)
                if has_next and exc.code in {429, 500, 503, 504}:
                    last_error = exc
                    continue
                raise GeminiAPIError(
                    f"Gemini Vision API error ({exc.code}): {detail}",
                    api_status_code=exc.code,
                ) from exc
            except (TimeoutError, httpx.TimeoutException, httpx2.TimeoutException) as exc:
                detail = _sanitize_message(str(exc), self._api_key)
                if has_next:
                    last_error = exc
                    continue
                raise GeminiTimeoutError(
                    f"Gemini Vision API request timed out after {self.timeout_ms} ms: {detail}"
                ) from exc
            except (
                ConnectionError,
                OSError,
                httpx.RequestError,
                httpx2.RequestError,
                requests.RequestException,
            ) as exc:
                detail = _sanitize_message(str(exc), self._api_key)
                raise GeminiNetworkError(
                    f"Network error calling Gemini Vision API: {detail}"
                ) from exc
            except Exception as exc:
                detail = _sanitize_message(str(exc), self._api_key)
                raise GeminiAPIError(f"Unexpected Gemini Vision failure: {detail}") from exc

        if response is None and last_error is not None:
            raise GeminiAPIError(f"Gemini Vision API failed across all configured models: {last_error}")

        if response is None:
            raise EmptyAIResponseError()

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise EmptyAIResponseError(
                "Gemini Vision API returned an empty response with no JSON content."
            )

        return raw_text.strip()
