"""
VisionOCR Agent Configuration.
All values overridable via environment variables or .env file.
Mandatory secrets validated at import time (fail-fast).
"""

import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Mandatory secrets (fail-fast if missing) ────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MONGODB_URI = os.getenv("MONGODB_URI", "")


def validate_config() -> None:
    """Validate mandatory configuration at startup. Call before processing."""
    errors = []
    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("sk-placeholder"):
        errors.append("OPENAI_API_KEY is not set or is a placeholder")
    if not MONGODB_URI or "placeholder" in MONGODB_URI:
        errors.append("MONGODB_URI is not set or is a placeholder")
    if errors:
        for e in errors:
            print(f"CONFIG ERROR: {e}", file=sys.stderr)
        raise SystemExit("Missing mandatory configuration. Set env vars or .env file.")


# ── OpenAI Vision ───────────────────────────────────────────────────────
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4.1")
VISION_MODEL_FALLBACK = os.getenv("VISION_MODEL_FALLBACK", "gpt-4.1-mini")
VISION_MAX_TOKENS = int(os.getenv("VISION_MAX_TOKENS", "16384"))
VISION_TEMPERATURE = float(os.getenv("VISION_TEMPERATURE", "0.1"))

# ── MongoDB ─────────────────────────────────────────────────────────────
MONGO_DB = os.getenv("MONGO_DB", "iField")
VISION_COLLECTION = os.getenv("VISION_COLLECTION", "drawingVision")

# ── AWS S3 ──────────────────────────────────────────────────────────────
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "ifieldsmart")

# ── PDF Processing ──────────────────────────────────────────────────────
DPI = int(os.getenv("DPI", "200"))
IMAGE_FORMAT = "png"
MAX_IMAGE_DIMENSION = int(os.getenv("MAX_IMAGE_DIMENSION", "2048"))

# ── Resource Limits ─────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "100"))
MAX_PAGES_PER_PDF = int(os.getenv("MAX_PAGES_PER_PDF", "200"))
PAGE_TIMEOUT_SECONDS = int(os.getenv("PAGE_TIMEOUT_SECONDS", "120"))

# ── Cost Controls ───────────────────────────────────────────────────────
MAX_COST_PER_PDF = float(os.getenv("MAX_COST_PER_PDF", "5.00"))
MAX_COST_PER_BATCH = float(os.getenv("MAX_COST_PER_BATCH", "100.00"))

# ── Retry ───────────────────────────────────────────────────────────────
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_BASE_DELAY = float(os.getenv("RETRY_BASE_DELAY", "2.0"))

# ── Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
TEMP_DIR = Path(os.getenv("TEMP_DIR", str(Path(tempfile.gettempdir()) / "visionocr")))
TEST_PDF_DIR = BASE_DIR / "tests" / "test_pdfs"

# ── Logging ─────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
