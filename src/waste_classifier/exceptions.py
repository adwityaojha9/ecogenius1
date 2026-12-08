"""Structured domain exceptions for the waste classification pipeline."""

from __future__ import annotations


class WasteClassifierError(Exception):
    """Base exception carrying an HTTP status code and machine-readable error code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "waste_classifier_error",
        status_code: int = 500,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ConfigurationError(WasteClassifierError):
    """Raised when required application configuration is invalid or incomplete."""

    def __init__(self, message: str, *, code: str = "configuration_error") -> None:
        super().__init__(message, code=code, status_code=500)


class MissingAPIKeyError(ConfigurationError):
    """Raised when the Gemini API key is missing or still set to a placeholder."""

    def __init__(
        self,
        message: str = "GEMINI_API_KEY is not configured. Set it in your .env file or environment.",
    ) -> None:
        super().__init__(message, code="missing_api_key")


class ImageInputError(WasteClassifierError):
    """Base exception for invalid, oversized, unsupported, or unreadable image inputs."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_image",
        status_code: int = 400,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code)


class ImageTooLargeError(ImageInputError):
    """Raised when an uploaded image or decoded payload exceeds the configured size limit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="image_too_large", status_code=413)


class UnsupportedImageFormatError(ImageInputError):
    """Raised when magic-byte or Pillow format checks reject an image format."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="unsupported_image_format", status_code=415)


class CorruptedImageError(ImageInputError):
    """Raised when an image fails Pillow verify() or pixel decoding."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="corrupted_image", status_code=400)


class UnclearImageError(ImageInputError):
    """Raised when an image is blank, near-uniform, or too blurry for reliable detection."""

    def __init__(
        self,
        message: str,
        *,
        blur_score: float | None = None,
        contrast_std: float | None = None,
    ) -> None:
        super().__init__(message, code="unclear_image", status_code=422)
        self.blur_score = blur_score
        self.contrast_std = contrast_std


class GeminiClientError(WasteClassifierError):
    """Base exception for upstream Gemini API, network, or response parsing failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "gemini_error",
        status_code: int = 502,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code)


class GeminiTimeoutError(GeminiClientError):
    """Raised when a Gemini API request times out."""

    def __init__(self, message: str = "Gemini Vision API request timed out.") -> None:
        super().__init__(message, code="gemini_timeout", status_code=504)


class GeminiNetworkError(GeminiClientError):
    """Raised when a network or transport error prevents reaching the Gemini API."""

    def __init__(self, message: str = "Network error communicating with Gemini Vision API.") -> None:
        super().__init__(message, code="gemini_network_error", status_code=503)


class GeminiAPIError(GeminiClientError):
    """Raised when the Gemini API returns an error status or rejects the request."""

    def __init__(
        self,
        message: str,
        *,
        api_status_code: int | None = None,
    ) -> None:
        super().__init__(message, code="gemini_api_error", status_code=502)
        self.api_status_code = api_status_code


class EmptyAIResponseError(GeminiClientError):
    """Raised when Gemini returns an empty response with no textual JSON payload."""

    def __init__(
        self,
        message: str = "Gemini Vision API returned an empty response.",
    ) -> None:
        super().__init__(message, code="empty_ai_response", status_code=502)


class InvalidAIResponseError(GeminiClientError):
    """Raised when Gemini returns malformed JSON or a response violating the output schema."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_ai_response", status_code=502)
