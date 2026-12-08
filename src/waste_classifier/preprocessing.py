"""Unified image input handling and hybrid Pillow + OpenCV preprocessing pipeline."""

from __future__ import annotations

import base64
import binascii
import os
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from waste_classifier.exceptions import (
    CorruptedImageError,
    ImageInputError,
    ImageTooLargeError,
    UnclearImageError,
    UnsupportedImageFormatError,
)

ImageSource = Union[bytes, bytearray, memoryview, str, os.PathLike[str], BinaryIO]

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_IMAGE_DIMENSION_PX = 16
MAX_DECODED_PIXELS = 40_000_000

_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+)(?:;[a-zA-Z0-9=._+-]+)*;base64,(?P<data>.+)$",
    re.DOTALL,
)
_ALLOWED_DATA_URL_MIMES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}


@dataclass(frozen=True)
class PreprocessedImage:
    """Processed JPEG bytes and spatial/quality metadata for Gemini inference."""

    image_bytes: bytes
    mime_type: str
    source_format: str
    oriented_width: int
    oriented_height: int
    processed_width: int
    processed_height: int
    blur_score: float
    contrast_std: float
    mean_luminance: float
    clahe_applied: bool


def detect_magic_format(data: bytes) -> str | None:
    """Identify image format exclusively from binary magic headers."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _decode_base64_string(raw: str, max_bytes: int) -> bytes:
    stripped = raw.strip()
    if not stripped:
        raise ImageInputError("Empty image data string provided.")

    b64_payload = stripped
    if stripped.lower().startswith("data:"):
        match = _DATA_URL_RE.match(stripped)
        if not match:
            raise ImageInputError("Malformed Data URL; expected 'data:image/<type>;base64,...'.")
        mime = match.group("mime").lower()
        if mime not in _ALLOWED_DATA_URL_MIMES:
            raise UnsupportedImageFormatError(
                f"Unsupported Data URL media type {mime!r}. Allowed: JPEG, PNG, WebP."
            )
        b64_payload = match.group("data")

    compact = "".join(b64_payload.split())
    if not compact:
        raise ImageInputError("Base64 image payload is empty.")

    # Quick upper-bound check before allocating memory for decoding.
    estimated_bytes = (len(compact) * 3) // 4
    if estimated_bytes > max_bytes + 4:
        raise ImageTooLargeError(
            f"Encoded image payload exceeds maximum allowed size of {max_bytes} bytes."
        )

    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageInputError(f"Invalid Base64 image encoding: {exc}") from exc

    if len(decoded) > max_bytes:
        raise ImageTooLargeError(
            f"Decoded image size ({len(decoded)} bytes) exceeds limit ({max_bytes} bytes)."
        )
    return decoded


def _read_stream_bounded(stream: BinaryIO, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = 65_536
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        if not isinstance(chunk, (bytes, bytearray)):
            raise ImageInputError("Image stream must produce binary bytes.")
        total += len(chunk)
        if total > max_bytes:
            raise ImageTooLargeError(
                f"Uploaded image exceeds maximum allowed size of {max_bytes} bytes."
            )
        chunks.append(bytes(chunk))
    return b"".join(chunks)


def normalize_input_bytes(source: ImageSource, *, max_bytes: int = 10 * 1024 * 1024) -> bytes:
    """Accept file uploads, binary blobs, streams, file paths, or Base64 Data URLs."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    elif isinstance(source, str):
        raw = _decode_base64_string(source, max_bytes)
    elif isinstance(source, os.PathLike):
        path = Path(source)
        if not path.is_file():
            raise ImageInputError(f"Image file not found: {path}")
        size = path.stat().st_size
        if size > max_bytes:
            raise ImageTooLargeError(
                f"Image file size ({size} bytes) exceeds limit ({max_bytes} bytes)."
            )
        raw = path.read_bytes()
    elif hasattr(source, "read"):
        raw = _read_stream_bounded(source, max_bytes)
    else:
        raise ImageInputError(f"Unsupported image input type: {type(source).__name__}.")

    if not raw:
        raise ImageInputError("Uploaded image payload is empty.")
    if len(raw) > max_bytes:
        raise ImageTooLargeError(
            f"Image size ({len(raw)} bytes) exceeds maximum allowed limit ({max_bytes} bytes)."
        )
    return raw


def _verify_and_decode_pillow(raw_bytes: bytes) -> tuple[Image.Image, str]:
    detected_format = detect_magic_format(raw_bytes)
    if detected_format not in ALLOWED_IMAGE_FORMATS:
        raise UnsupportedImageFormatError(
            "Unsupported or unrecognized image format. Only valid JPEG, PNG, and WebP files are accepted."
        )

    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_DECODED_PIXELS
    try:
        # First pass: structural validation via verify() on a dedicated BytesIO handle.
        try:
            with Image.open(BytesIO(raw_bytes)) as verify_img:
                verify_img.verify()
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(f"Image dimensions exceed safe pixel limits: {exc}") from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
            raise CorruptedImageError(f"Image failed integrity verification: {exc}") from exc

        # Second pass: decode full pixel buffer (verify() invalidates the first handle).
        try:
            img = Image.open(BytesIO(raw_bytes))
            actual_format = (img.format or "").upper()
            if actual_format != detected_format:
                img.close()
                raise UnsupportedImageFormatError(
                    f"Image header mismatch: magic bytes indicate {detected_format}, "
                    f"but decoder reported {actual_format or 'unknown'}."
                )
            img.load()
        except UnsupportedImageFormatError:
            raise
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(f"Image dimensions exceed safe pixel limits: {exc}") from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
            raise CorruptedImageError(f"Image pixel data is corrupted or truncated: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit

    return img, detected_format


def _flatten_alpha_to_rgb(img: Image.Image) -> Image.Image:
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def _downscale_inter_area(rgb: np.ndarray, max_dimension: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    largest_side = max(height, width)
    if largest_side <= max_dimension:
        return rgb

    scale = max_dimension / float(largest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _apply_adaptive_clahe(
    rgb: np.ndarray,
    *,
    mean_luminance: float,
    contrast_std: float,
) -> np.ndarray:
    """Enhance shadowy or low-contrast lighting in LAB space without shifting hue."""
    is_dark_or_low_contrast = mean_luminance < 115.0 or contrast_std < 45.0
    clip_limit = 2.5 if is_dark_or_low_contrast else 1.5

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    if is_dark_or_low_contrast:
        return enhanced_rgb
    return cv2.addWeighted(rgb, 0.5, enhanced_rgb, 0.5, 0)


def preprocess_image(
    source: ImageSource,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    max_dimension: int = 1280,
    jpeg_quality: int = 90,
    blur_threshold: float = 25.0,
    blank_std_threshold: float = 5.0,
    enable_clahe: bool = True,
) -> PreprocessedImage:
    """Run the unified Pillow + OpenCV preprocessing pipeline on an uploaded image or frame."""
    raw_bytes = normalize_input_bytes(source, max_bytes=max_bytes)
    img, source_format = _verify_and_decode_pillow(raw_bytes)

    try:
        # Correct EXIF orientation BEFORE resizing so Gemini box_2d matches user display.
        img = ImageOps.exif_transpose(img)
        oriented_width, oriented_height = img.size
        if oriented_width < MIN_IMAGE_DIMENSION_PX or oriented_height < MIN_IMAGE_DIMENSION_PX:
            raise ImageInputError(
                f"Image dimensions ({oriented_width}x{oriented_height}) are too small; "
                f"minimum is {MIN_IMAGE_DIMENSION_PX}x{MIN_IMAGE_DIMENSION_PX}px."
            )

        rgb_image = _flatten_alpha_to_rgb(img)
        rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    finally:
        img.close()

    resized_rgb = _downscale_inter_area(rgb_array, max_dimension=max_dimension)
    processed_height, processed_width = resized_rgb.shape[:2]

    gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
    contrast_std = float(np.std(gray))
    if contrast_std < blank_std_threshold:
        raise UnclearImageError(
            "Image appears blank or lacks sufficient visual contrast.",
            blur_score=0.0,
            contrast_std=contrast_std,
        )

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < blur_threshold:
        raise UnclearImageError(
            f"Image is too blurry for reliable waste classification "
            f"(sharpness={blur_score:.2f}, minimum={blur_threshold:.2f}).",
            blur_score=blur_score,
            contrast_std=contrast_std,
        )

    mean_luminance = float(np.mean(gray))
    if enable_clahe:
        final_rgb = _apply_adaptive_clahe(
            resized_rgb,
            mean_luminance=mean_luminance,
            contrast_std=contrast_std,
        )
    else:
        final_rgb = resized_rgb

    out_buffer = BytesIO()
    Image.fromarray(final_rgb, mode="RGB").save(
        out_buffer,
        format="JPEG",
        quality=jpeg_quality,
        optimize=True,
    )

    return PreprocessedImage(
        image_bytes=out_buffer.getvalue(),
        mime_type="image/jpeg",
        source_format=source_format,
        oriented_width=oriented_width,
        oriented_height=oriented_height,
        processed_width=processed_width,
        processed_height=processed_height,
        blur_score=blur_score,
        contrast_std=contrast_std,
        mean_luminance=mean_luminance,
        clahe_applied=enable_clahe,
    )
