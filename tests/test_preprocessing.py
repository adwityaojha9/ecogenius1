"""Tests for unified input handling, magic-byte validation, EXIF, and Pillow+OpenCV preprocessing."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.conftest import (
    make_blank_bytes,
    make_blurry_bytes,
    make_dark_shadowy_bytes,
    make_exif_oriented_jpeg,
    make_no_waste_bytes,
    make_plastic_bottle_bytes,
    make_transparent_png_bytes,
)
from waste_classifier.exceptions import (
    CorruptedImageError,
    ImageInputError,
    ImageTooLargeError,
    UnclearImageError,
    UnsupportedImageFormatError,
)
from waste_classifier.preprocessing import detect_magic_format, preprocess_image


def test_unified_input_formats_bytes_stream_path_and_data_url(tmp_path: Path) -> None:
    raw = make_plastic_bottle_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    data_url = f"data:image/jpeg;base64,{b64}"

    img_file = tmp_path / "bottle.jpg"
    img_file.write_bytes(raw)

    res_bytes = preprocess_image(raw)
    res_stream = preprocess_image(BytesIO(raw))
    res_path = preprocess_image(img_file)
    res_data_url = preprocess_image(data_url)

    for res in (res_bytes, res_stream, res_path, res_data_url):
        assert res.mime_type == "image/jpeg"
        assert res.source_format == "JPEG"
        assert res.oriented_width == 640
        assert res.oriented_height == 480
        assert detect_magic_format(res.image_bytes) == "JPEG"


def test_webp_magic_byte_verification_and_conversion() -> None:
    raw_jpg = make_plastic_bottle_bytes()
    webp_buf = BytesIO()
    with Image.open(BytesIO(raw_jpg)) as img:
        img.save(webp_buf, format="WEBP", quality=90)

    res = preprocess_image(webp_buf.getvalue())
    assert res.source_format == "WEBP"
    assert res.mime_type == "image/jpeg"
    assert detect_magic_format(res.image_bytes) == "JPEG"


def test_magic_byte_blocks_renamed_text_svg_bmp_and_non_image_data_urls() -> None:
    with pytest.raises(UnsupportedImageFormatError):
        preprocess_image(b"This is plain text disguised as bottle.jpg")

    with pytest.raises(UnsupportedImageFormatError):
        preprocess_image(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")

    # Valid BMP image bytes (unsupported format by policy)
    bmp_buf = BytesIO()
    Image.new("RGB", (200, 200), (100, 150, 200)).save(bmp_buf, format="BMP")
    with pytest.raises(UnsupportedImageFormatError):
        preprocess_image(bmp_buf.getvalue())

    fake_svg_data_url = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode()
    with pytest.raises(UnsupportedImageFormatError):
        preprocess_image(fake_svg_data_url)


def test_pillow_verify_blocks_corrupted_file_with_valid_magic_header() -> None:
    valid_jpeg = make_plastic_bottle_bytes()
    # Keep valid JPEG magic header (\xff\xd8\xff) but corrupt/truncate body
    corrupted = valid_jpeg[:24] + b"\x00\x11\x22\x33corrupted"
    with pytest.raises(CorruptedImageError):
        preprocess_image(corrupted)


def test_rejects_oversized_upload_before_decoding() -> None:
    raw = make_plastic_bottle_bytes()
    with pytest.raises(ImageTooLargeError):
        preprocess_image(raw, max_bytes=1000)

    data_url = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
    with pytest.raises(ImageTooLargeError):
        preprocess_image(data_url, max_bytes=1000)


def test_rejects_empty_input() -> None:
    with pytest.raises(ImageInputError):
        preprocess_image(b"")
    with pytest.raises(ImageInputError):
        preprocess_image("   ")


def test_exif_orientation_corrected_before_resizing() -> None:
    # Raw JPEG pixels are 600x400 with EXIF Orientation=6 -> oriented display is 400x600.
    exif_jpeg = make_exif_oriented_jpeg(orientation=6)
    res = preprocess_image(exif_jpeg, max_dimension=300)

    assert res.oriented_width == 400
    assert res.oriented_height == 600
    assert res.processed_width == 200
    assert res.processed_height == 300


def test_alpha_channel_flattened_to_rgb_jpeg() -> None:
    rgba_png = make_transparent_png_bytes()
    res = preprocess_image(rgba_png)

    assert res.source_format == "PNG"
    assert res.mime_type == "image/jpeg"
    with Image.open(BytesIO(res.image_bytes)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
        # Top-left corner was transparent -> flattened onto white (near 255)
        corner = out_img.getpixel((5, 5))
        assert min(corner) > 235


def test_aspect_ratio_preserving_inter_area_downscaling() -> None:
    # 2400x1200 image -> max_dimension=1000 -> 1000x500
    large = make_plastic_bottle_bytes(width=2400, height=1200)
    res = preprocess_image(large, max_dimension=1000)

    assert res.oriented_width == 2400
    assert res.oriented_height == 1200
    assert res.processed_width == 1000
    assert res.processed_height == 500


def test_blur_and_blank_checks_reject_unclear_frames_but_allow_no_waste_scene() -> None:
    no_waste = make_no_waste_bytes()
    ok_res = preprocess_image(no_waste)
    assert ok_res.blur_score >= 25.0

    blurry = make_blurry_bytes()
    with pytest.raises(UnclearImageError) as blur_exc:
        preprocess_image(blurry)
    assert blur_exc.value.code == "unclear_image"
    assert blur_exc.value.blur_score is not None

    blank = make_blank_bytes()
    with pytest.raises(UnclearImageError) as blank_exc:
        preprocess_image(blank)
    assert blank_exc.value.code == "unclear_image"


def test_clahe_enhances_dark_shadowy_images() -> None:
    dark = make_dark_shadowy_bytes()
    without_clahe = preprocess_image(dark, enable_clahe=False, blur_threshold=5.0)
    with_clahe = preprocess_image(dark, enable_clahe=True, blur_threshold=5.0)

    arr_no = np.asarray(Image.open(BytesIO(without_clahe.image_bytes)).convert("L"))
    arr_yes = np.asarray(Image.open(BytesIO(with_clahe.image_bytes)).convert("L"))
    assert float(np.std(arr_yes)) > float(np.std(arr_no))
    assert float(np.mean(arr_yes)) > float(np.mean(arr_no))
