"""FastAPI application providing unified waste classification endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile

from waste_classifier.config import PROJECT_ROOT, Settings, load_settings
from waste_classifier.exceptions import ImageInputError, ImageTooLargeError, WasteClassifierError
from waste_classifier.pipeline import WasteClassificationPipeline
from waste_classifier.preprocessing import ImageSource
from waste_classifier.schemas import ClassificationResponse

STATIC_INDEX_PATH = PROJECT_ROOT / "static" / "index.html"


async def _extract_image_source(request: Request, max_image_bytes: int) -> ImageSource:
    """Extract an ImageSource from multipart upload, Base64 JSON, or raw binary body."""
    content_length_header = request.headers.get("content-length")
    if content_length_header:
        try:
            content_length = int(content_length_header)
        except ValueError:
            content_length = 0
        # Allow headroom for multipart boundaries or ~1.37x Base64 encoding overhead.
        max_envelope_bytes = max_image_bytes * 2 + 65_536
        if content_length > max_envelope_bytes:
            raise ImageTooLargeError(
                f"Request payload ({content_length} bytes) exceeds maximum allowed size."
            )

    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()

    if content_type == "multipart/form-data":
        form = await request.form()
        candidate = form.get("file") or form.get("image") or form.get("frame")
        if candidate is None:
            raise ImageInputError(
                "Multipart request must include a 'file' upload or 'image' Base64 field."
            )
        if isinstance(candidate, UploadFile):
            return candidate.file
        if isinstance(candidate, str):
            return candidate
        raise ImageInputError("Unsupported multipart field value for image input.")

    if content_type == "application/json":
        try:
            body: Any = await request.json()
        except Exception as exc:
            raise ImageInputError(f"Malformed JSON request body: {exc}") from exc
        if not isinstance(body, dict):
            raise ImageInputError("JSON request body must be an object containing 'image'.")
        raw_image = body.get("image") or body.get("image_data") or body.get("frame")
        if not isinstance(raw_image, str):
            raise ImageInputError(
                "JSON request body must contain a Base64 Data URL string in 'image'."
            )
        return raw_image

    # Raw binary blob (e.g. image/jpeg, image/png, image/webp, application/octet-stream)
    raw_bytes = await request.body()
    if not raw_bytes:
        raise ImageInputError(
            "Empty request body. Upload a file (multipart/form-data), send a Base64 Data URL "
            "(application/json), or post raw image bytes."
        )
    return raw_bytes


def create_app(
    *,
    pipeline: WasteClassificationPipeline | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or (pipeline.settings if pipeline else load_settings())
    active_pipeline = pipeline or WasteClassificationPipeline(settings=resolved_settings)

    app = FastAPI(
        title="AI Waste Classification API",
        version="0.1.0",
        description=(
            "Preprocesses uploaded images or live camera frames with Pillow + OpenCV, "
            "runs multi-object waste classification via Google Gemini Vision, and returns "
            "schema-validated JSON results."
        ),
    )
    app.state.pipeline = active_pipeline

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.url.path.startswith("/api/") or request.url.path in {
            "/classify",
            "/health",
            "/categories",
        }:
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(WasteClassifierError)
    async def handle_classifier_error(
        _request: Request,
        exc: WasteClassifierError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        _exc: Exception,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected error occurred while processing the request.",
                }
            },
        )

    @app.get("/", include_in_schema=False)
    async def index() -> Any:
        if STATIC_INDEX_PATH.is_file():
            return FileResponse(STATIC_INDEX_PATH)
        return {"message": "AI Waste Classification API is running. Visit /docs for OpenAPI UI."}

    @app.get("/health")
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        current_pipeline: WasteClassificationPipeline = app.state.pipeline
        return {
            "status": "ok",
            "api_key_configured": current_pipeline.settings.has_api_key,
            "model": current_pipeline.settings.gemini_model,
            "category_count": len(current_pipeline.category_config.categories),
        }

    @app.get("/categories")
    @app.get("/api/categories")
    async def get_categories() -> dict[str, Any]:
        current_pipeline: WasteClassificationPipeline = app.state.pipeline
        return {
            "categories": [
                {
                    "name": entry.name,
                    "description": entry.description,
                    "recyclable": entry.recyclable,
                }
                for entry in current_pipeline.category_config.categories
            ],
            "fallback_category": current_pipeline.category_config.fallback_category,
        }

    @app.post(
        "/api/classify",
        response_model=ClassificationResponse,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "file": {"type": "string", "format": "binary"},
                            },
                            "required": ["file"],
                        }
                    },
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "image": {
                                    "type": "string",
                                    "description": "Base64 Data URL (e.g. data:image/jpeg;base64,...)",
                                }
                            },
                            "required": ["image"],
                        }
                    },
                    "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                    "image/png": {"schema": {"type": "string", "format": "binary"}},
                    "image/webp": {"schema": {"type": "string", "format": "binary"}},
                },
            }
        },
    )
    @app.post(
        "/classify",
        response_model=ClassificationResponse,
        include_in_schema=False,
    )
    async def classify(request: Request) -> ClassificationResponse:
        current_pipeline: WasteClassificationPipeline = app.state.pipeline
        source = await _extract_image_source(
            request,
            max_image_bytes=current_pipeline.settings.max_image_bytes,
        )
        return await run_in_threadpool(current_pipeline.classify, source)

    return app
