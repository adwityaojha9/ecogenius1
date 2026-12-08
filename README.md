# AI-Powered Waste Classification (Preprocessing + Gemini Vision)

An end-to-end Python and FastAPI system that accepts uploaded waste images (`multipart/form-data`), live camera frames (Base64 Data URLs), or raw image binary blobs, runs a hybrid **Pillow + OpenCV** preprocessing pipeline, detects and classifies multiple waste items via the official **Google Gen AI Python SDK (`google-genai`)**, and returns strictly schema-validated JSON.

## Features

- **Unified Input Handling**: Single `/classify` endpoint and `preprocess_image()` entry point supporting `multipart/form-data`, Base64 Data URLs (`application/json`), raw binary blobs (`image/jpeg`, `image/png`, `image/webp`), file paths, and binary streams.
- **True Magic-Byte & Structural Verification**: Validates binary magic headers (`JPEG`, `PNG`, `WEBP`) and Pillow's `Image.verify()` + `load()` to block renamed, truncated, or corrupted uploads.
- **EXIF Orientation Correction**: Uses `ImageOps.exif_transpose()` before downscaling so returned bounding boxes align accurately with upright on-screen display.
- **Hybrid Pillow + OpenCV Pipeline**:
  - Pillow handles safe decoding, EXIF transposition, alpha-channel flattening onto white RGB backgrounds, and clean JPEG encoding.
  - OpenCV handles aspect-ratio-preserving `cv2.INTER_AREA` downscaling, blank/low-contrast and Laplacian blur sanity checks, and adaptive lighting enhancement (CLAHE in LAB color space).
- **Configurable 7-Category System**: Categories are isolated in `config/categories.json` (currently holding 7 placeholder slots `Category_1`–`Category_7` until you provide your final 7 names) plus an `"unknown"` fallback.
- **Structured Gemini Vision Integration & Strict JSON Validation**: Uses `response_mime_type="application/json"` and `response_json_schema` via `google-genai`, then validates every field and maps normalized `box_2d` coordinates (`[ymin, xmin, ymax, xmax]`) to pixel-bounded `{x, y, width, height}` boxes.

## Project Structure

```text
waste_mangment_photo/
├── config/
│   └── categories.json              # Configurable 7 waste categories + "unknown" fallback
├── src/
│   └── waste_classifier/
│       ├── __init__.py              # Public package exports
│       ├── app.py                   # FastAPI server (/classify, /categories, /health, /)
│       ├── categories.py            # Category JSON loader, validator, prompt formatter
│       ├── config.py                # .env settings loader with safe key redaction
│       ├── exceptions.py            # Typed exceptions mapped to HTTP status codes
│       ├── gemini_client.py         # Google Gen AI SDK wrapper (timeouts, retries/errors)
│       ├── pipeline.py              # End-to-end preprocessing -> Gemini -> validation flow
│       ├── preprocessing.py         # Unified input, magic bytes, EXIF, OpenCV & Pillow
│       ├── schemas.py               # Pydantic schemas + Gemini JSON Schema builder
│       └── validation.py            # Strict JSON validation & box_2d pixel rescaling
├── static/
│   └── index.html                   # Minimal upload & webcam test UI (zero API keys)
├── tests/
│   ├── conftest.py                  # Synthetic test image generators & mock Gemini client
│   ├── test_categories.py           # 7-category config validation tests
│   ├── test_gemini_client.py        # Gemini SDK wrapper, timeout, network & error tests
│   ├── test_live_gemini.py          # Optional live Gemini smoke test (RUN_LIVE_GEMINI_TESTS=1)
│   ├── test_pipeline_and_api.py     # End-to-end tests for the 5 required scenarios & API
│   ├── test_preprocessing.py        # Magic bytes, EXIF, alpha, blur/blank, CLAHE tests
│   └── test_validation.py           # Strict output JSON & boundary coordinate tests
├── .env.example                     # Environment variable template
├── .gitignore
├── main.py                          # Uvicorn/CLI entrypoint (serve & classify commands)
├── pyproject.toml                   # Package & pytest configuration
└── requirements.txt                 # Pinned minimum dependencies
```

## Setup & Installation (VS Code / Windows PowerShell)

1. Open the project folder in VS Code and open an integrated PowerShell terminal (`Ctrl+~`).

2. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(If PowerShell execution policy blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or invoke `.\.venv\Scripts\python.exe` directly.)*

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Configure your Gemini API key securely in `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

   Open `.env` and replace `your_gemini_api_key_here` with your real Google Gemini API key. Never commit `.env` or put your key in `static/index.html`.

5. Configure your final 7 waste categories in `config/categories.json`:

   Edit `config/categories.json` and replace `Category_1` through `Category_7` (and their descriptions) with your 7 final category names. Keep exactly 7 items in `"categories"`.

## Running the Project in VS Code

### 1. Start the FastAPI Server + Browser Test UI

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Or using `main.py`:

```powershell
.\.venv\Scripts\python.exe main.py serve --reload
```

Then open in your browser:
- Upload & Camera Test UI: `http://127.0.0.1:8000/`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`
- Configured Categories: `http://127.0.0.1:8000/categories`

### 2. Classify an Image from the Terminal (CLI)

```powershell
.\.venv\Scripts\python.exe main.py classify path\to\waste_photo.jpg
```

### 3. Example API Requests (`POST /classify`)

**Multipart file upload (PowerShell):**

```powershell
curl.exe -X POST "http://127.0.0.1:8000/classify" -F "file=@path\to\waste_photo.jpg"
```

**Base64 Data URL JSON (live camera frame):**

```json
POST /classify
Content-Type: application/json

{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
}
```

**Expected Output Schema:**

```json
{
  "items": [
    {
      "label": "Plastic water bottle",
      "category": "Category_1",
      "confidence": 0.95,
      "recyclable": true,
      "bounding_box": {
        "x": 100,
        "y": 150,
        "width": 200,
        "height": 300
      }
    }
  ]
}
```

## Running Tests

Run the full automated unit & API test suite (mocked Gemini responses; no API quota spent):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run the optional live Gemini Vision smoke test (requires a valid `GEMINI_API_KEY` in `.env` or environment):

```powershell
$env:RUN_LIVE_GEMINI_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -v -m live
```
