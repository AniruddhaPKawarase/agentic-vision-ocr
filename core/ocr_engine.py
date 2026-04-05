"""
Engine 1.5: Tesseract OCR for text rendered as vector graphics.

Simple, reliable approach:
- Tier 2: Crop-OCR garbled fitz blocks
- Tier 3: Full tile OCR with deduplication against fitz blocks

No zone merge (VLM handles paragraph assembly via key_notes/general_notes).
Tesseract extracts individual lines; VLM reads the image and provides
complete, properly ordered note transcriptions.
"""

import logging
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("visionocr.ocr")

_TESSERACT_AVAILABLE = False
try:
    import pytesseract
    if shutil.which("tesseract"):
        _TESSERACT_AVAILABLE = True
        logger.info("Tesseract OCR available")
    else:
        logger.warning("pytesseract installed but tesseract binary not found")
except ImportError:
    logger.warning("pytesseract not installed")


@dataclass(frozen=True)
class OCRBlock:
    text: str
    bbox_pt: tuple   # (x0, y0, x1, y1) in PDF points
    bbox_px: tuple   # (x, y, w, h) in pixels
    confidence: float
    page: int
    source: str
    lines_merged: int = 1


def is_available() -> bool:
    return _TESSERACT_AVAILABLE


def is_block_garbled(text: str) -> bool:
    """Detect broken font cmap in fitz text."""
    if not text or not text.strip():
        return True
    clean = text.strip()
    total = len(clean)
    if total == 0:
        return True

    readable = sum(
        1 for c in clean
        if c.isascii() and (c.isalnum() or c in " .,;:!?'\"-/\\()[]{}@#$%&*+=<>~`^|_\n\t\r°")
    )
    bad = sum(1 for c in clean if ord(c) == 0xFFFD or (ord(c) < 32 and c not in "\n\r\t"))

    if total >= 4:
        freq = Counter(clean.replace(" ", "").replace("\n", ""))
        if freq:
            top_char, top_count = freq.most_common(1)[0]
            if not top_char.isascii() and top_count / max(total, 1) > 0.4:
                return True

    if bad / total > 0.05:
        return True
    if readable / total < 0.50:
        return True
    return False


def ocr_crop_block(
    image_path: str, bbox_pt: tuple,
    page_w_pt: float, page_h_pt: float,
    page_num: int,
) -> Optional[OCRBlock]:
    """Crop a specific region and OCR it."""
    if not _TESSERACT_AVAILABLE:
        return None

    from PIL import Image

    try:
        img = Image.open(image_path)
        img_w, img_h = img.size
        sx = img_w / page_w_pt
        sy = img_h / page_h_pt

        x0, y0, x1, y1 = bbox_pt
        pad = 8
        cx0 = max(0, int(x0 * sx) - pad)
        cy0 = max(0, int(y0 * sy) - pad)
        cx1 = min(img_w, int(x1 * sx) + pad)
        cy1 = min(img_h, int(y1 * sy) + pad)

        if cx1 <= cx0 or cy1 <= cy0:
            return None

        crop = img.crop((cx0, cy0, cx1, cy1))
        cw, ch = crop.size
        if cw < 100 or ch < 30:
            scale = max(100 / max(cw, 1), 30 / max(ch, 1), 2.0)
            crop = crop.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)

        crop_path = tempfile.mktemp(suffix=".png")
        crop.save(crop_path)
        img.close()

        try:
            text = pytesseract.image_to_string(crop_path, config="--psm 6 --oem 3").strip()
        finally:
            try:
                os.remove(crop_path)
            except OSError:
                pass

        if text and len(text) > 2:
            return OCRBlock(
                text=text,
                bbox_pt=bbox_pt,
                bbox_px=(cx0, cy0, cx1 - cx0, cy1 - cy0),
                confidence=0.85,
                page=page_num,
                source="block_ocr",
            )
    except Exception as e:
        logger.warning(f"Crop OCR failed: {type(e).__name__}")
    return None


def _run_tile_ocr(tile_path: str, dpi: int = 300) -> List[OCRBlock]:
    """Run Tesseract on a tile image. Returns OCRBlock list."""
    if not _TESSERACT_AVAILABLE:
        return []

    from PIL import Image

    px_to_pt = 72.0 / dpi

    try:
        data = pytesseract.image_to_data(
            Image.open(tile_path),
            output_type=pytesseract.Output.DICT,
            config="--psm 3 --oem 3",
        )
    except Exception as e:
        logger.error(f"Tesseract tile OCR failed: {type(e).__name__}")
        return []

    n = len(data["text"])
    blocks: List[OCRBlock] = []
    i = 0

    while i < n:
        conf = int(data["conf"][i])
        if conf < 25 or not data["text"][i].strip():
            i += 1
            continue

        ln = data["line_num"][i]
        bn = data["block_num"][i]
        pn = data["par_num"][i]
        words = []
        x0 = data["left"][i]
        y0 = data["top"][i]
        x1 = data["left"][i] + data["width"][i]
        y1 = data["top"][i] + data["height"][i]
        total_conf = 0

        while (i < n and data["line_num"][i] == ln and
               data["block_num"][i] == bn and data["par_num"][i] == pn):
            c = int(data["conf"][i])
            t = data["text"][i].strip()
            if c >= 25 and t:
                words.append(t)
                x0 = min(x0, data["left"][i])
                y0 = min(y0, data["top"][i])
                x1 = max(x1, data["left"][i] + data["width"][i])
                y1 = max(y1, data["top"][i] + data["height"][i])
                total_conf += c
            i += 1

        if words:
            text = " ".join(words)
            if len(text.strip()) <= 1:
                continue
            blocks.append(OCRBlock(
                text=text,
                bbox_pt=(
                    round(x0 * px_to_pt, 1), round(y0 * px_to_pt, 1),
                    round(x1 * px_to_pt, 1), round(y1 * px_to_pt, 1),
                ),
                bbox_px=(x0, y0, x1 - x0, y1 - y0),
                confidence=round(total_conf / len(words) / 100.0, 3),
                page=0,
                source="tesseract_ocr",
            ))

    logger.info(f"Tesseract tile OCR: {len(blocks)} lines from {tile_path}")
    return blocks


def run_three_tier_ocr(
    image_path: str,
    tile_paths: List[str],
    fitz_blocks: list,
    page_width_pt: float,
    page_height_pt: float,
    page_num: int,
    dpi: int = 300,
) -> List[OCRBlock]:
    """Three-tier OCR: garbled crop + tile OCR + dedup."""
    if not _TESSERACT_AVAILABLE:
        return []

    results: List[OCRBlock] = []
    fitz_texts_lower = {b.text.lower().strip() for b in fitz_blocks}

    # Tier 2: Crop-OCR garbled blocks
    garbled_count = 0
    for b in fitz_blocks:
        if is_block_garbled(b.text):
            garbled_count += 1
            ob = ocr_crop_block(image_path, b.bbox, page_width_pt, page_height_pt, page_num)
            if ob:
                results.append(ob)

    if garbled_count > 0:
        logger.info(f"Page {page_num} Tier 2: {garbled_count} garbled, {len(results)} re-OCR'd")

    # Tier 3: Full tile OCR
    fitz_char_count = sum(len(b.text) for b in fitz_blocks)
    good_blocks = sum(1 for b in fitz_blocks if not is_block_garbled(b.text))
    needs_tier3 = good_blocks < 100 and fitz_char_count < 2000

    if needs_tier3:
        all_ocr = []
        if tile_paths:
            for tp in tile_paths:
                all_ocr.extend(_run_tile_ocr(tp, dpi))
        else:
            all_ocr.extend(_run_tile_ocr(image_path, dpi))

        # Dedup against fitz text
        for ob in all_ocr:
            if ob.text.lower().strip() in fitz_texts_lower:
                continue
            results.append(OCRBlock(
                text=ob.text,
                bbox_pt=ob.bbox_pt,
                bbox_px=ob.bbox_px,
                confidence=ob.confidence,
                page=page_num,
                source=ob.source,
            ))

        logger.info(f"Page {page_num} Tier 3: {len(results)} OCR blocks after dedup")

    return results
