"""
Production-ready Flask wrapper for PDF OCR extraction.
V4: Three-tier hybrid extraction for construction drawings.

ARCHITECTURE:
  Tier 1 — Fitz native: reads standard fonts (Arial, Times, etc.)
  Tier 2 — Block crop-OCR: fitz detects block bbox but can't decode
           the font → crop that rectangle from rendered image → OCR the crop
  Tier 3 — Auto-zone full-page OCR: fitz detects ZERO blocks (SHX vector
           fonts, scanned sheets) → full-page OCR → auto-detect note
           zones by clustering wide text lines → merge lines into
           paragraphs within each zone

WHY THIS WORKS FOR ALL CONSTRUCTION DRAWINGS:
  - Standard fonts → Tier 1 (fast, no OCR overhead)
  - Subset/custom CAD fonts → Tier 2 (preserves fitz grouping)
  - SHX vector fonts → Tier 3 (OCR + spatial clustering)
  - Scanned drawings → Tier 3
  - Mixed fonts on same page → all three tiers run together

WHAT CHANGED FROM V1 (ocr_attempt_f_api5-1.py):
  1. Added Tesseract OCR (lazy-loaded, optional PaddleOCR)
  2. Per-block garbled text detection
  3. Auto-zone detection (finds where notes are on ANY layout)
  4. Line merge within zones (reconstructs paragraphs from OCR lines)
  5. Fixed missing ClientError import (crashed on S3 404s)
  6. Added extractionSource + zone fields to payloads
  7. Deduplication between fitz and OCR results

INSTALL ON SERVER:
  sudo apt-get install -y tesseract-ocr
  pip install pytesseract Pillow
  # Optional (better accuracy, especially rotated text):
  pip install paddlepaddle paddleocr
"""
import os
import re
import json
import time
import logging
import requests
import tempfile
from datetime import datetime, timezone
from typing import List, Optional, Tuple, Dict
from threading import Thread
from collections import Counter, defaultdict
import boto3
import botocore
from botocore.exceptions import ClientError
import fitz  # PyMuPDF
import pdfplumber
from flask import Flask, request, jsonify
from pymongo import MongoClient, errors as pymongo_errors
from werkzeug.utils import secure_filename
from queue import Queue, Empty
from flask import Response, stream_with_context

print("🚀 STARTING APPLICATION LOAD (V4 — three-tier hybrid OCR)...")

# ============================================================================
# OCR Engines — lazy-loaded
# ============================================================================
_paddle_ocr_engine = None
_tesseract_available = None

def get_paddle_engine():
    """Lazy-init PaddleOCR. Returns engine or 'UNAVAILABLE'."""
    global _paddle_ocr_engine
    if _paddle_ocr_engine is None:
        try:
            from paddleocr import PaddleOCR
            _paddle_ocr_engine = PaddleOCR(
                use_angle_cls=True, lang='en', use_gpu=False,
                show_log=False, det_db_thresh=0.2, det_db_box_thresh=0.3,
                rec_batch_num=16,
            )
            print("✅ PaddleOCR engine loaded")
        except Exception:
            _paddle_ocr_engine = "UNAVAILABLE"
    return _paddle_ocr_engine

def get_tesseract():
    """Check if pytesseract + Tesseract binary are available."""
    global _tesseract_available
    if _tesseract_available is None:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            _tesseract_available = True
            print("✅ Tesseract OCR available")
        except Exception:
            _tesseract_available = False
            print("⚠️ Tesseract not available")
    return _tesseract_available

# Increase PIL pixel limit for large construction drawings (up to 200MP)
try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 200_000_000
except ImportError:
    pass

# ============================================================================
# Configuration
# ============================================================================
MONGO_URI = os.environ.get("MONGO_URI", "mongodb+srv://sagars:6yL7uXLV2i2r4Jtt@cluster0.tghwq0t.mongodb.net/iField?retryWrites=true&w=majority&appName=Cluster0")
MONGO_DB = os.environ.get("MONGO_DB", "iField")
MONGO_COLLECTION = os.environ.get("MONGO_COLLECTION", "drawing")

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
S3_BUCKET_NAME = os.environ.get("S3_BUCKET_NAME", 'ifieldsmart')

LOCAL_TEMP_DIR = os.environ.get("LOCAL_TEMP_DIR", "/var/tmp/paddleocr_input")
LOCAL_OUTPUT_BASE = os.environ.get("LOCAL_OUTPUT_BASE", "/home/ubuntu/PaddleOCR/pdf_out")
EXTRACTED_DATA_DIR = os.environ.get("EXTRACTED_DATA_DIR", "/home/ubuntu/PaddleOCR/pdf_out")

DPI = int(os.environ.get("DPI", "300"))

GET_NEXT_DRAWING_URL = os.environ.get("GET_NEXT_DRAWING_URL", "https://rest.ifieldsmart.com/api/v1/Drawing/GetNextPendingDrawingForOCR")
UPDATE_OCR_STATUS_URL = os.environ.get("UPDATE_OCR_STATUS_URL", "https://rest.ifieldsmart.com/api/v1/Drawing/UpdateDrawingOCRStatus")
INIT_JOB_URL = os.environ.get("INIT_JOB_URL", "https://rest.ifieldsmart.com/api/drawingset/job/init")
UPDATE_JOB_STATUS_URL = os.environ.get("UPDATE_JOB_STATUS_URL", "https://rest.ifieldsmart.com/api/drawingset/job/update-status")
API_AUTH_TOKEN = os.environ.get("API_AUTH_TOKEN", "")
API_HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {API_AUTH_TOKEN}"}

for d in (LOCAL_TEMP_DIR, LOCAL_OUTPUT_BASE, EXTRACTED_DATA_DIR):
    os.makedirs(d, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("ocr_flask_v4")

# ── MongoDB ──
try:
    mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    mongo_client.admin.command('ping')
    db = mongo_client[MONGO_DB]
    collection = db[MONGO_COLLECTION]
    print("🎉 MONGODB CONNECTED")
except Exception as e:
    print(f"❌ MONGODB FAILED: {e}")
    collection = None

# ── S3 ──
s3_client = None
if S3_BUCKET_NAME:
    try:
        s3_client = boto3.client("s3", region_name=AWS_REGION)
        print("✅ S3 client created")
    except Exception as e:
        print(f"❌ S3 FAILED: {e}")


# ============================================================================
# External API Functions
# ============================================================================
def get_next_pending_drawing(project_id: int, set_id: int):
    try:
        url = f"{GET_NEXT_DRAWING_URL}?projectId={project_id}&setId={set_id}"
        res = requests.get(url, headers=API_HEADERS, timeout=30)
        data = res.json()
        if res.status_code == 200:
            if not data:
                return None
            return data[0] if isinstance(data, list) else data
        return None
    except Exception as e:
        print(f"❌ Error fetching next pending drawing: {e}")
        return None


# ============================================================================
# S3 Helpers
# ============================================================================
def normalize_s3_key(bucket_path: str, file_name: str) -> str:
    if not bucket_path:
        return file_name or ""
    bucket_path = bucket_path.strip("/")
    if bucket_path.startswith(S3_BUCKET_NAME + "/"):
        bucket_path = bucket_path[len(S3_BUCKET_NAME) + 1:]
    if bucket_path.lower().endswith(file_name.lower()):
        return bucket_path
    return f"{bucket_path}/{file_name}" if bucket_path else file_name


def download_pdf_from_s3(s3_key: str, local_path: str, retries: int = 3) -> bool:
    try:
        s3_client.head_object(Bucket=S3_BUCKET_NAME, Key=s3_key)
    except ClientError as e:
        if e.response['Error']['Code'] == '404':
            print(f"⚠️ S3 file not found: {s3_key}")
            return False
        raise
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            s3_client.download_file(S3_BUCKET_NAME, s3_key, local_path)
            if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
                return True
            raise RuntimeError("Downloaded file is empty")
        except Exception as e:
            print(f"❌ Download attempt {attempt}: {e}")
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)


def upload_file_to_s3(local_path: str, s3_key: str, retries: int = 2) -> None:
    if not s3_client:
        raise RuntimeError("S3 client not configured")
    for attempt in range(1, retries + 1):
        try:
            s3_client.upload_file(local_path, S3_BUCKET_NAME, s3_key)
            return
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(1.0 * attempt)


# ============================================================================
# Text Utilities
# ============================================================================
def extract_tables(pdf_path: str):
    tables_data = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    tables = page.extract_tables()
                    for t in tables:
                        rows = [[cell.strip() if cell else "" for cell in row] for row in t if any(row)]
                        if rows:
                            tables_data.append({"page": i, "rows": rows})
                except Exception:
                    continue
    except Exception:
        pass
    return tables_data


def is_valid_text(text: str) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) <= 2:
        return False
    exclusions = {"DWG TITLE:", "SCALE:", "DRAWN BY:", "CHECKED BY:", "DATE:", "PAGE:", "DWG NO.:"}
    if t.upper() in {e.upper() for e in exclusions}:
        return False
    if re.match(r'^[^a-zA-Z0-9]+$', t):
        return False
    if re.match(r'^-?\d+(\.\d+)?$', t):
        return False
    return True


def extract_contacts(text: str):
    emails = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", text)
    phones = re.findall(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}", text)
    websites = re.findall(r"(?:https?://)?(?:www\.)[a-zA-Z0-9\.-]+\.[a-z]{2,}", text)
    addresses = re.findall(
        r"\d{1,5}\s[\w\s\.,#-]+(?:Street|St|Ave|Avenue|Road|Rd|Boulevard|Blvd|NY|NJ|CA|TX|USA)", text, re.I
    )
    return {
        "emails": list(set(emails)),
        "phone_numbers": list(set(phones)),
        "websites": list(set(websites)),
        "addresses": list(set(addresses))
    }


def extract_measurements(text: str):
    patterns = [
        r"\d+'\s*-\s*\d+\"",
        r"R\s*=\s*\d+\.?\d*\s*(m|mm|ft|in)?",
        r"Scale\s*[:=]\s*[\d/\"'\-\s]+",
        r"Lat[:\s]*\d+\.\d+°?\s*[NS]",
        r"Long[:\s]*\d+\.\d+°?\s*[EW]"
    ]
    matches = []
    for p in patterns:
        matches.extend(re.findall(p, text))
    return list(set(matches))


def create_mongo_payload(base_payload: dict) -> dict:
    mongo_payload = base_payload.copy()
    mongo_payload.pop("contacts", None)
    mongo_payload.pop("measurements", None)
    return mongo_payload


def normalize_pdf(file_path: str) -> bool:
    if not os.path.exists(file_path):
        return False
    temp_path = file_path + ".tmp"
    try:
        doc = fitz.open(file_path)
        modified = False
        for page in doc:
            if page.rotation != 0:
                page.set_rotation(0)
                modified = True
        if modified:
            doc.save(temp_path, deflate=True, clean=True)
            doc.close()
            os.replace(temp_path, file_path)
        else:
            doc.close()
        return True
    except Exception as e:
        print(f"❌ PDF normalization failed: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return False


# ============================================================================
# TIER 2: Block-level garbled detection + crop OCR
# ============================================================================
def is_block_garbled(text: str) -> bool:
    """Detect if a single fitz text block has garbled output from broken font cmap."""
    if not text or not text.strip():
        return True
    clean = text.strip()
    total = len(clean)
    if total == 0:
        return True

    readable = sum(
        1 for c in clean
        if c.isascii() and (c.isalnum() or c in ' .,;:!?\'"-/\\()[]{}@#$%&*+=<>~`^|_\n\t\r°')
    )
    readable_ratio = readable / total

    bad = sum(1 for c in clean if ord(c) == 0xFFFD or (ord(c) < 32 and c not in '\n\r\t'))
    bad_ratio = bad / total

    if total >= 4:
        freq = Counter(clean.replace(' ', '').replace('\n', ''))
        if freq:
            top_char, top_count = freq.most_common(1)[0]
            if not top_char.isascii() and top_count / max(total, 1) > 0.4:
                return True

    if bad_ratio > 0.05:
        return True
    if readable_ratio < 0.50:
        return True
    return False


def ocr_crop(img_path: str, bbox_pt: tuple, page_w_pt: float, page_h_pt: float,
             img_w_px: int, img_h_px: int) -> str:
    """Crop rendered page image to a block's bbox and OCR just that crop."""
    from PIL import Image
    x0, y0, x1, y1 = bbox_pt
    sx = img_w_px / page_w_pt
    sy = img_h_px / page_h_pt
    pad = 8
    cx0 = max(0, int(x0 * sx) - pad)
    cy0 = max(0, int(y0 * sy) - pad)
    cx1 = min(img_w_px, int(x1 * sx) + pad)
    cy1 = min(img_h_px, int(y1 * sy) + pad)
    if cx1 <= cx0 or cy1 <= cy0:
        return ""
    try:
        img = Image.open(img_path)
        crop = img.crop((cx0, cy0, cx1, cy1))
        cw, ch = crop.size
        if cw < 100 or ch < 30:
            scale = max(100 / max(cw, 1), 30 / max(ch, 1), 2.0)
            crop = crop.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)
        crop_path = tempfile.mktemp(suffix=".png")
        crop.save(crop_path)
        result = ""
        engine = get_paddle_engine()
        if engine and engine != "UNAVAILABLE":
            try:
                res = engine.ocr(crop_path, cls=True)
                if res and res[0]:
                    result = " ".join(l[1][0].strip() for l in res[0] if l[1][0].strip() and l[1][1] >= 0.3)
            except Exception:
                pass
        if not result and get_tesseract():
            try:
                import pytesseract
                result = pytesseract.image_to_string(crop_path, config='--psm 6 --oem 3').strip()
            except Exception:
                pass
        try:
            os.remove(crop_path)
        except OSError:
            pass
        return result
    except Exception:
        return ""


# ============================================================================
# TIER 3: Full-page OCR with auto-zone detection + line merge
# ============================================================================
def run_fullpage_ocr(img_path: str, dpi: int) -> list:
    """
    Run OCR on full rendered page image.
    Returns list of line-level dicts with pixel coordinates.
    """
    ocr_lines = []
    px_to_pt = 72.0 / dpi

    # Try PaddleOCR first (better for construction drawings)
    engine = get_paddle_engine()
    if engine and engine != "UNAVAILABLE":
        try:
            results = engine.ocr(img_path, cls=True)
            if results and results[0]:
                for line in results[0]:
                    bbox = line[0]
                    text = line[1][0].strip()
                    conf = line[1][1]
                    if not text or conf < 0.3:
                        continue
                    xs = [p[0] for p in bbox]
                    ys = [p[1] for p in bbox]
                    ocr_lines.append({
                        "text": text,
                        "x0_px": int(min(xs)), "y0_px": int(min(ys)),
                        "x1_px": int(max(xs)), "y1_px": int(max(ys)),
                        "conf": round(conf, 3), "engine": "paddle"
                    })
                print(f"   🔍 PaddleOCR: {len(ocr_lines)} lines")
                return ocr_lines
        except Exception as e:
            print(f"   ⚠️ PaddleOCR failed: {e}")

    # Tesseract fallback
    if get_tesseract():
        try:
            import pytesseract
            from PIL import Image
            data = pytesseract.image_to_data(
                Image.open(img_path),
                output_type=pytesseract.Output.DICT,
                config='--psm 11 --oem 3'
            )
            n = len(data['text'])
            i = 0
            while i < n:
                if int(data['conf'][i]) < 40 or not data['text'][i].strip():
                    i += 1
                    continue
                ln, bn, pn = data['line_num'][i], data['block_num'][i], data['par_num'][i]
                words, x0, y0, x1, y1, tc = [], data['left'][i], data['top'][i], \
                    data['left'][i] + data['width'][i], data['top'][i] + data['height'][i], 0
                while (i < n and data['line_num'][i] == ln and
                       data['block_num'][i] == bn and data['par_num'][i] == pn):
                    c = int(data['conf'][i])
                    t = data['text'][i].strip()
                    if c >= 30 and t:
                        words.append(t)
                        x0 = min(x0, data['left'][i])
                        y0 = min(y0, data['top'][i])
                        x1 = max(x1, data['left'][i] + data['width'][i])
                        y1 = max(y1, data['top'][i] + data['height'][i])
                        tc += c
                    i += 1
                if words:
                    text = " ".join(words)
                    if len(text.strip()) <= 1:
                        continue
                    ocr_lines.append({
                        "text": text,
                        "x0_px": x0, "y0_px": y0, "x1_px": x1, "y1_px": y1,
                        "conf": round(tc / len(words) / 100.0, 3), "engine": "tesseract"
                    })
            print(f"   🔍 Tesseract: {len(ocr_lines)} lines")
        except Exception as e:
            print(f"   ❌ Tesseract failed: {e}")

    return ocr_lines


def detect_zones_and_merge(ocr_lines: list, img_w: int, img_h: int, px_to_pt: float) -> list:
    """
    Auto-detect note zones by finding clusters of wide text lines,
    then merge OCR lines into paragraphs within each zone.

    Works for ANY drawing layout — notes can be left, center, bottom, wherever.
    """
    note_prefix_re = re.compile(r'^\d+[\.\)]\s')

    # Convert to pt for analysis
    for l in ocr_lines:
        l["x0_pt"] = l["x0_px"] * px_to_pt
        l["y0_pt"] = l["y0_px"] * px_to_pt
        l["x1_pt"] = l["x1_px"] * px_to_pt
        l["y1_pt"] = l["y1_px"] * px_to_pt
        l["w_pt"] = (l["x1_px"] - l["x0_px"]) * px_to_pt

    # Find wide text lines (>120pt) — these are note text, not scattered labels
    wide_lines = [l for l in ocr_lines if l["w_pt"] > 120 and l["conf"] >= 0.55]

    # Cluster wide lines by x-position (bucket to nearest 50pt)
    x_buckets = defaultdict(list)
    for l in wide_lines:
        bucket = round(l["x0_pt"] / 50) * 50
        x_buckets[bucket].append(l)

    # Build zones from x-buckets with 3+ lines
    raw_zones = []
    for x, bucket_lines in x_buckets.items():
        if len(bucket_lines) >= 3:
            raw_zones.append({
                "name": f"notes_x{x}",
                "x_min_pt": min(l["x0_pt"] for l in bucket_lines) - 20,
                "x_max_pt": max(l["x1_pt"] for l in bucket_lines) + 20,
                "y_min_pt": min(l["y0_pt"] for l in bucket_lines) - 30,
                "y_max_pt": max(l["y1_pt"] for l in bucket_lines) + 30,
            })

    # Merge overlapping zones
    merged_zones = []
    for z in raw_zones:
        merged = False
        for mz in merged_zones:
            if (z["x_min_pt"] < mz["x_max_pt"] + 50 and z["x_max_pt"] > mz["x_min_pt"] - 50 and
                z["y_min_pt"] < mz["y_max_pt"] + 50 and z["y_max_pt"] > mz["y_min_pt"] - 50):
                mz["x_min_pt"] = min(mz["x_min_pt"], z["x_min_pt"])
                mz["x_max_pt"] = max(mz["x_max_pt"], z["x_max_pt"])
                mz["y_min_pt"] = min(mz["y_min_pt"], z["y_min_pt"])
                mz["y_max_pt"] = max(mz["y_max_pt"], z["y_max_pt"])
                merged = True
                break
        if not merged:
            merged_zones.append(z.copy())

    # Assign ALL lines (not just wide) to zones, merge within zones
    result_blocks = []
    assigned_ids = set()

    for zone in merged_zones:
        zone_lines = []
        for l in ocr_lines:
            if (zone["x_min_pt"] <= l["x0_pt"] <= zone["x_max_pt"] and
                zone["y_min_pt"] <= l["y0_pt"] <= zone["y_max_pt"]):
                zone_lines.append(l)
                assigned_ids.add(id(l))

        if not zone_lines:
            continue

        zone_lines.sort(key=lambda l: (l["y0_pt"], l["x0_pt"]))

        # Merge into paragraphs: split on y-gap > 12pt, numbered prefix, or x-shift
        groups = [[zone_lines[0]]]
        for j in range(1, len(zone_lines)):
            prev = groups[-1][-1]
            curr = zone_lines[j]
            y_gap = curr["y0_pt"] - prev["y1_pt"]
            x_shift = abs(curr["x0_pt"] - groups[-1][0]["x0_pt"])

            split = (y_gap > 12 or note_prefix_re.match(curr["text"]) or x_shift > 30)
            if split:
                groups.append([curr])
            else:
                groups[-1].append(curr)

        for g in groups:
            text = " ".join(l["text"] for l in g)
            if not is_valid_text(text):
                continue
            result_blocks.append({
                "text": text,
                "x0_pt": min(l["x0_pt"] for l in g),
                "y0_pt": min(l["y0_pt"] for l in g),
                "x1_pt": max(l["x1_pt"] for l in g),
                "y1_pt": max(l["y1_pt"] for l in g),
                "conf": sum(l["conf"] for l in g) / len(g),
                "source": "ocr_zone_merged",
                "lines_merged": len(g)
            })

    # Remaining lines (scattered labels — not in any zone)
    for l in ocr_lines:
        if id(l) not in assigned_ids:
            if not is_valid_text(l["text"]):
                continue
            if l["conf"] < 0.55:
                continue
            result_blocks.append({
                "text": l["text"],
                "x0_pt": l["x0_pt"], "y0_pt": l["y0_pt"],
                "x1_pt": l["x1_pt"], "y1_pt": l["y1_pt"],
                "conf": l["conf"],
                "source": "ocr_label",
                "lines_merged": 1
            })

    return result_blocks


# ============================================================================
# MAIN: process_pdf — three-tier extraction
# ============================================================================
def process_pdf(pdf_local_path: str, output_dir: str, pdf_id: str,
                s3_prefix: str, drawing_meta: dict, dpi: int = DPI) -> bool:
    """
    Three-tier extraction:
      Tier 1 — Fitz native (standard fonts)
      Tier 2 — Block crop-OCR (garbled fonts, fitz has bbox)
      Tier 3 — Auto-zone full-page OCR (SHX/scanned, fitz has no blocks)
    """
    print(f"\n📄 PROCESSING PDF: {os.path.basename(pdf_local_path)}")
    normalize_pdf(pdf_local_path)

    try:
        doc = fitz.open(pdf_local_path)
        print(f"✅ PDF opened: {len(doc)} pages")
    except Exception as e:
        print(f"❌ Failed to open PDF: {e}")
        return False

    os.makedirs(output_dir, exist_ok=True)
    pt_to_px = dpi / 144.0
    px_to_pt = 72.0 / dpi

    tables = extract_tables(pdf_local_path)
    all_payloads = []
    mongo_payloads = []
    stats = {"native": 0, "block_ocr": 0, "zone_ocr": 0, "labels": 0, "pages": len(doc)}

    for page_index in range(len(doc)):
        page_num = page_index + 1
        try:
            fitz_page = doc[page_index]
            page_rect = fitz_page.rect
            text_blocks = fitz_page.get_text("blocks")
            txt_blocks = [b for b in text_blocks if b[6] == 0 and b[4].strip()]

            # ── Separate good vs garbled fitz blocks ──
            good_blocks = []
            garbled_blocks = []
            for b in txt_blocks:
                if is_block_garbled(b[4].strip()):
                    garbled_blocks.append(b)
                else:
                    good_blocks.append(b)

            # Track fitz block bboxes for deduplication
            fitz_bboxes = []
            for b in txt_blocks:
                fitz_bboxes.append((b[0], b[1], b[2], b[3]))

            # ── TIER 1: Use good fitz blocks as-is ──
            for block in good_blocks:
                x0, y0, x1, y1, text_raw, block_no, block_type = block
                text_label = text_raw.strip()
                if not is_valid_text(text_label):
                    continue
                _add_payload(text_label, x0, y0, x1, y1, pt_to_px,
                             drawing_meta, pdf_id, page_num, None, "fitz_native",
                             all_payloads, mongo_payloads)
                stats["native"] += 1

            # ── Decide if we need OCR ──
            # Tier 2: garbled blocks exist
            # Tier 3: check if page has many vector drawings (SHX fonts)
            #         or very few fitz blocks relative to page complexity.
            #         Construction drawings with SHX fonts typically have
            #         10,000+ vector objects but <50 text blocks.
            vector_count = len(fitz_page.get_drawings())
            fitz_char_count = len(fitz_page.get_text("text").strip())

            # SHX detection: many vectors + few blocks + low char count.
            # High char count (>2000) means fitz IS reading the text fine
            # even if there are many vectors (e.g. E0_02 panel schedules).
            has_shx_text = (vector_count > 5000 and
                            len(good_blocks) < 100 and
                            fitz_char_count < 2000)
            needs_tier2 = len(garbled_blocks) > 0
            needs_tier3 = has_shx_text or len(good_blocks) < 5
            needs_ocr = needs_tier2 or needs_tier3
            if has_shx_text:
                print(f"   📃 Page {page_num}: {vector_count} vectors, "
                      f"{len(good_blocks)} blocks, {fitz_char_count} chars → SHX detected")
            page_img_path = None
            img_w, img_h = 0, 0

            if needs_ocr:
                try:
                    zoom = dpi / 72.0
                    pix = fitz_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                    page_img_path = tempfile.mktemp(suffix=".png")
                    pix.save(page_img_path)
                    from PIL import Image
                    with Image.open(page_img_path) as img:
                        img_w, img_h = img.size
                except Exception as e:
                    print(f"   ❌ Page render failed: {e}")
                    page_img_path = None

            # ── TIER 2: Crop-OCR garbled fitz blocks ──
            if garbled_blocks and page_img_path:
                print(f"   📃 Page {page_num}: {len(garbled_blocks)} garbled blocks → crop OCR")
                for block in garbled_blocks:
                    x0, y0, x1, y1, text_raw, block_no, block_type = block
                    ocr_text = ocr_crop(
                        page_img_path, (x0, y0, x1, y1),
                        page_rect.width, page_rect.height, img_w, img_h
                    )
                    if ocr_text and is_valid_text(ocr_text):
                        _add_payload(ocr_text, x0, y0, x1, y1, pt_to_px,
                                     drawing_meta, pdf_id, page_num, None, "block_ocr",
                                     all_payloads, mongo_payloads)
                        stats["block_ocr"] += 1

            # ── TIER 3: Full-page OCR for text fitz can't see at all ──
            if page_img_path and needs_tier3:
                print(f"   📃 Page {page_num}: Tier 3 → full-page OCR + auto-zone merge")
                ocr_lines = run_fullpage_ocr(page_img_path, dpi)

                if ocr_lines:
                    ocr_blocks = detect_zones_and_merge(ocr_lines, img_w, img_h, px_to_pt)

                    # Deduplicate: skip OCR blocks that overlap existing fitz blocks
                    for ob in ocr_blocks:
                        if _overlaps_any(ob, fitz_bboxes):
                            continue
                        text_label = ob["text"]
                        if not is_valid_text(text_label):
                            continue
                        _add_payload(text_label, ob["x0_pt"], ob["y0_pt"],
                                     ob["x1_pt"], ob["y1_pt"], pt_to_px,
                                     drawing_meta, pdf_id, page_num,
                                     round(ob.get("conf", 0), 3), ob["source"],
                                     all_payloads, mongo_payloads)
                        if ob["source"] == "ocr_zone_merged":
                            stats["zone_ocr"] += 1
                        else:
                            stats["labels"] += 1

            # Cleanup
            if page_img_path:
                try:
                    os.remove(page_img_path)
                except OSError:
                    pass

        except Exception as e:
            print(f"❌ Error on page {page_num}: {e}")
            continue

    doc.close()

    print(f"📊 Stats: {stats['native']} native, {stats['block_ocr']} block-OCR, "
          f"{stats['zone_ocr']} zone-OCR, {stats['labels']} labels")

    # ── Write JSON ──
    combined_json_path = os.path.join(output_dir, f"{pdf_id}_full_payload.json")
    try:
        with open(combined_json_path, "w", encoding="utf-8") as cf:
            json.dump({
                "payloads": all_payloads,
                "tables": tables,
                "extraction_stats": stats
            }, cf, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"❌ Failed writing JSON: {e}")
        return False

    # ── S3 upload ──
    if s3_client and s3_prefix:
        try:
            s3_key = normalize_s3_key(s3_prefix, os.path.basename(combined_json_path))
            upload_file_to_s3(combined_json_path, s3_key)
            s3_url = f"s3://{S3_BUCKET_NAME}/{s3_key}"
            for p in all_payloads:
                p["ocrJsonS3Path"] = s3_url
            for p in mongo_payloads:
                p["ocrJsonS3Path"] = s3_url
        except Exception as e:
            print(f"❌ S3 upload failed: {e}")

    # ── MongoDB ──
    if collection is not None and mongo_payloads:
        try:
            BATCH = 1000
            inserted_ids = []
            for i in range(0, len(mongo_payloads), BATCH):
                res = collection.insert_many(mongo_payloads[i:i+BATCH], ordered=False)
                inserted_ids.extend(res.inserted_ids)
            print(f"🗄️ MongoDB: {len(inserted_ids)} docs inserted")
        except pymongo_errors.BulkWriteError as bwe:
            print(f"⚠️ MongoDB partial write: {len(bwe.details.get('writeErrors', []))}")
        except Exception as e:
            print(f"❌ MongoDB failed: {e}")

    print(f"✅ COMPLETED: {len(all_payloads)} payloads, {len(tables)} tables")
    return True


def _add_payload(text_label, x0, y0, x1, y1, pt_to_px,
                 drawing_meta, pdf_id, page_num, score, source,
                 all_payloads, mongo_payloads):
    """Build payload and append to both lists."""
    x_min_px = x0 * pt_to_px
    y_min_px = y0 * pt_to_px
    x_max_px = x1 * pt_to_px
    y_max_px = y1 * pt_to_px
    if x_max_px <= x_min_px or y_max_px <= y_min_px:
        return
    scaled_x = int(round(x_min_px))
    scaled_y = int(round(y_min_px))
    width = int(round(x_max_px - x_min_px))
    height = int(round(y_max_px - y_min_px))
    if width <= 0 or height <= 0:
        return

    contacts = extract_contacts(text_label)
    measurements = extract_measurements(text_label)
    iso_now = datetime.now(timezone.utc).isoformat()

    payload = {
        "projectId": drawing_meta.get("ProjectId"),
        "setId": drawing_meta.get("SetId"),
        "setName": drawing_meta.get("SetName"),
        "tradeId": drawing_meta.get("TradeId"),
        "setTrade": drawing_meta.get("TradeName"),
        "drawingId": drawing_meta.get("DrawingId"),
        "drawingName": drawing_meta.get("DrawingName"),
        "drawingTitle": drawing_meta.get("DrawingTitle"),
        "s3BucketPath": drawing_meta.get("BucketPath"),
        "pdfName": pdf_id,
        "page": page_num,
        "ocrJsonS3Path": None,
        "text": text_label,
        "score": score,
        "x": scaled_x,
        "y": scaled_y,
        "width": width,
        "height": height,
        "contacts": contacts,
        "measurements": measurements,
        "extractionSource": source,
        "isDeleted": False,
        "createdAt": iso_now,
        "updatedAt": iso_now,
        "__v": 0
    }
    all_payloads.append(payload)
    mongo_payloads.append(create_mongo_payload(payload))


def _overlaps_any(ocr_block: dict, fitz_bboxes: list, threshold: float = 0.4) -> bool:
    """Check if an OCR block overlaps any fitz bbox significantly."""
    ax0, ay0 = ocr_block["x0_pt"], ocr_block["y0_pt"]
    ax1, ay1 = ocr_block["x1_pt"], ocr_block["y1_pt"]
    a_area = max((ax1 - ax0) * (ay1 - ay0), 1)

    for bx0, by0, bx1, by1 in fitz_bboxes:
        ix0 = max(ax0, bx0)
        iy0 = max(ay0, by0)
        ix1 = min(ax1, bx1)
        iy1 = min(ay1, by1)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / a_area > threshold:
                return True
    return False


# ============================================================================
# Flask App & Endpoints
# ============================================================================
app = Flask(__name__)
log_queue = Queue()
job_logs = {}
current_processing = None
processing_queue = Queue()


def log(msg):
    print(msg, flush=True)
    log_queue.put(msg)


def background_processor():
    global current_processing
    while True:
        try:
            job = processing_queue.get(timeout=1)
            project_id, set_id = job
            current_processing = job
            job_id = None
            try:
                init_response = initialize_job(project_id, set_id)
                if not init_response:
                    continue
                if init_response.get("Status") == "AlreadyRunning":
                    continue
                job_id = init_response.get("JobId")
                if not job_id:
                    continue
                update_job_status(job_id, "Running")
                process_project_drawings(project_id, set_id)
                update_job_status(job_id, "Completed")
                print(f"✅ Job completed. JobId={job_id}")
            except Exception as e:
                print(f"❌ Processing failed: {e}")
                if job_id:
                    update_job_status(job_id, "Failed", str(e))
            finally:
                current_processing = None
                processing_queue.task_done()
        except Empty:
            continue


def update_ocr_status(drawing_id: int, status: int):
    try:
        url = f"{UPDATE_OCR_STATUS_URL}?drawingId={drawing_id}&status={status}"
        res = requests.post(url, headers=API_HEADERS, timeout=10)
        return res.status_code == 200
    except Exception as e:
        print(f"❌ OCR status error: {e}")
        return False


def initialize_job(project_id: int, set_id: int):
    try:
        res = requests.post(INIT_JOB_URL, json={"ProjectId": project_id, "SetId": set_id},
                            headers=API_HEADERS, timeout=30)
        return res.json() if res.status_code == 200 else None
    except Exception as e:
        print(f"❌ Job init: {e}")
        return None


def update_job_status(job_id: int, status: str, error_message: str = None):
    payload = {"JobId": job_id, "Status": status}
    if error_message:
        payload["ErrorMessage"] = error_message
    try:
        requests.post(UPDATE_JOB_STATUS_URL, json=payload, headers=API_HEADERS, timeout=30)
    except Exception as e:
        print(f"❌ Job update: {e}")


def process_project_drawings(project_id, set_id):
    log(f"🔄 PROCESSING PROJECT {project_id}, SET {set_id}")
    while True:
        drawing = get_next_pending_drawing(project_id, set_id)
        if not drawing:
            log("✅ No more pending drawings")
            break
        drawing_id = drawing.get("DrawingId")
        file_name = drawing.get("FileName", "").strip()
        bucket_path = drawing.get("BucketPath", "").strip()
        if not drawing_id or not file_name or not bucket_path:
            update_ocr_status(drawing_id, 0)
            continue
        try:
            update_ocr_status(drawing_id, 2)
            pdf_name = os.path.splitext(file_name)[0]
            s3_key = normalize_s3_key(bucket_path, file_name)
            local_pdf_path = os.path.join(LOCAL_TEMP_DIR, file_name)
            output_dir = os.path.join(LOCAL_OUTPUT_BASE, pdf_name)
            os.makedirs(output_dir, exist_ok=True)
            download_pdf_from_s3(s3_key, local_pdf_path)
            success = process_pdf(local_pdf_path, output_dir, pdf_name, bucket_path + "/", drawing)
            update_ocr_status(drawing_id, 1 if success else 0)
            log(f"{'✅' if success else '❌'} DrawingId {drawing_id}")
        except Exception as e:
            log(f"❌ Exception DrawingId {drawing_id}: {e}")
            update_ocr_status(drawing_id, 0)


# ── Routes ──
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "version": "v4", "processing": current_processing,
                    "queue_length": processing_queue.qsize()})

@app.route("/", methods=["GET"])
def root():
    return jsonify({"service": "OCR API v4 (three-tier hybrid)", "status": "running"}), 200

@app.route("/process_drawings", methods=["POST"])
def api_process_drawings():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data"}), 400
        project_id = data.get("projectId")
        set_id = data.get("setId")
        if not project_id or not set_id:
            return jsonify({"error": "projectId and setId required"}), 400
        job = (int(project_id), int(set_id))

        def stream_logs():
            yield " \n"
            log(f"NEW REQUEST projectId={project_id}, setId={set_id}")
            if job != current_processing:
                processing_queue.put(job)
                yield json.dumps({"type": "status", "message": "Job queued"}) + "\n"
            else:
                yield json.dumps({"type": "info", "message": "Already processing"}) + "\n"
                return
            while True:
                try:
                    msg = log_queue.get(timeout=1)
                    yield json.dumps({"type": "log", "message": msg}) + "\n"
                    yield " \n"
                except Exception:
                    if current_processing != job:
                        yield json.dumps({"type": "done", "message": "Complete"}) + "\n"
                        break

        return Response(stream_with_context(stream_logs()), headers={
            "Content-Type": "application/json",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/logs", methods=["GET"])
def get_logs():
    pid, sid = request.args.get("projectId"), request.args.get("setId")
    if not pid or not sid:
        return jsonify({"error": "projectId and setId required"}), 400
    job = (int(pid), int(sid))
    return jsonify({"job": job, "status": "running" if job == current_processing else "idle",
                    "logs": job_logs.get(job, [])})

@app.route("/queue_status", methods=["GET"])
def queue_status():
    return jsonify({"current_processing": current_processing, "queue_length": processing_queue.qsize()})

@app.route("/clear_queue", methods=["POST"])
def clear_queue():
    global current_processing
    while not processing_queue.empty():
        try:
            processing_queue.get_nowait()
            processing_queue.task_done()
        except Empty:
            break
    current_processing = None
    return jsonify({"status": "cleared"})


# ── Start ──
processor_thread = Thread(target=background_processor, daemon=True)
processor_thread.start()
print("✅ FLASK APP READY (V4 — three-tier hybrid OCR)")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=False)
