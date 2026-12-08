"""Entrypoint for running the FastAPI server or classifying a local image via CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn

from waste_classifier.app import create_app
from waste_classifier.exceptions import WasteClassifierError
from waste_classifier.pipeline import WasteClassificationPipeline

app = create_app()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Waste Classification server and CLI utility."
    )
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI web server.")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port number.")
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload during development.",
    )

    classify_parser = subparsers.add_parser(
        "classify",
        help="Classify a local waste image file and print validated JSON.",
    )
    classify_parser.add_argument("image_path", help="Path to a JPEG, PNG, or WebP image.")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "classify":
        pipeline = WasteClassificationPipeline()
        try:
            result = pipeline.classify(Path(args.image_path))
        except WasteClassifierError as exc:
            error_payload = {"error": {"code": exc.code, "message": exc.message}}
            print(json.dumps(error_payload, indent=2), file=sys.stderr)
            return 1
        print(result.model_dump_json(indent=2))
        return 0

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8000)
    reload_enabled = getattr(args, "reload", False)
    uvicorn.run("main:app", host=host, port=port, reload=reload_enabled)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
