"""
Engine 1: PyMuPDF-based PDF processor.
Extracts text blocks with bounding boxes, tables, and page images.

Hardened for production:
- Input validation (file size, page count, PDF header, encryption)
- Rotation normalization
- Resource-safe: try/finally on document handles
- Unicode sanitization preserving construction-meaningful chars
- No over-filtering — keeps ALL text for VLM interpretation
"""

import gc
import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import fitz  # PyMuPDF
import pdfplumber

from config import DPI, MAX_FILE_SIZE_MB, MAX_IMAGE_DIMENSION, MAX_PAGES_PER_PDF

logger = logging.getLogger("visionocr.pdf")


@dataclass(frozen=True)
class TextBlock:
    text: str
    bbox: tuple  # (x0, y0, x1, y1) in points
    page: int
    font: str = ""
    font_size: float = 0.0


@dataclass(frozen=True)
class TableData:
    page: int
    rows: list


@dataclass(frozen=True)
class PageResult:
    page_number: int
    image_path: str
    tile_paths: List[str]  # high-res crops for large drawings
    blocks: List[TextBlock]
    tables: List[TableData]
    page_width: float
    page_height: float
    fonts_used: List[str]
    text_layer_chars: int
    has_images: bool


class PDFValidationError(Exception):
    """Raised when a PDF fails validation checks."""


def validate_pdf(pdf_path: str) -> None:
    """Validate PDF before processing. Raises PDFValidationError on failure."""
    path = Path(pdf_path)

    if not path.exists():
        raise PDFValidationError(f"File not found: {pdf_path}")

    if not path.suffix.lower() == ".pdf":
        raise PDFValidationError(f"Not a PDF file: {pdf_path}")

    # Check file magic bytes
    with open(pdf_path, "rb") as f:
        header = f.read(5)
    if not header.startswith(b"%PDF"):
        raise PDFValidationError(
            f"Invalid PDF header (got {header!r}): {pdf_path}"
        )

    # Check file size
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise PDFValidationError(
            f"PDF too large: {size_mb:.1f}MB (limit: {MAX_FILE_SIZE_MB}MB)"
        )

    # Check symlinks
    if path.is_symlink():
        raise PDFValidationError(f"Symlinks not allowed: {pdf_path}")


def _normalize_rotation(doc: fitz.Document) -> bool:
    """Remove page rotations so rendering and coordinates are consistent."""
    modified = False
    for page in doc:
        if page.rotation != 0:
            page.set_rotation(0)
            modified = True
    if modified:
        logger.info("Normalized page rotations to 0")
    return modified


def _sanitize_text(text: str) -> str:
    """Clean text while preserving meaningful special characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201C": '"', "\u201D": '"',
        "\u2013": "-", "\u2014": "--",
        "\u00A0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.strip()


def render_page_image(page: fitz.Page, output_dir: Path, page_num: int) -> str:
    """Render a PDF page to PNG for the overview (capped at MAX_IMAGE_DIMENSION)."""
    mat = fitz.Matrix(DPI / 72.0, DPI / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)

    if pix.width > MAX_IMAGE_DIMENSION or pix.height > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / max(pix.width, pix.height)
        del pix
        gc.collect()
        new_mat = fitz.Matrix(scale * DPI / 72.0, scale * DPI / 72.0)
        pix = page.get_pixmap(matrix=new_mat, alpha=False)

    output_path = str(output_dir / f"page_{page_num}.png")
    pix.save(output_path)
    width, height = pix.width, pix.height
    del pix
    gc.collect()

    logger.info(f"Page {page_num}: rendered {width}x{height} -> {output_path}")
    return output_path


def render_page_tiles(page: fitz.Page, output_dir: Path, page_num: int) -> List[str]:
    """Render high-res tile crops for large drawings where text is too small at 2048px.

    Strategy: split into left third (notes/schedules) and right section (drawing area).
    Each tile is rendered at 300 DPI for maximum text readability.
    Only creates tiles for large drawings (>24 inches in either dimension).
    """
    page_width_in = page.rect.width / 72.0
    page_height_in = page.rect.height / 72.0

    # Only tile large drawings — small ones are fine at overview resolution
    if page_width_in <= 24 and page_height_in <= 24:
        return []

    tile_dpi = 300
    mat = fitz.Matrix(tile_dpi / 72.0, tile_dpi / 72.0)
    tiles = []

    # Tile 1: Left third (where notes/key notes/schedules usually are)
    left_rect = fitz.Rect(0, 0, page.rect.width * 0.35, page.rect.height)
    left_pix = page.get_pixmap(matrix=mat, clip=left_rect, alpha=False)
    left_path = str(output_dir / f"page_{page_num}_tile_left.png")
    left_pix.save(left_path)
    logger.info(f"Page {page_num} tile_left: {left_pix.width}x{left_pix.height}")
    del left_pix
    gc.collect()
    tiles.append(left_path)

    # Tile 2: Right portion (main drawing area)
    right_rect = fitz.Rect(page.rect.width * 0.35, 0, page.rect.width, page.rect.height)
    right_pix = page.get_pixmap(matrix=mat, clip=right_rect, alpha=False)

    # Cap the right tile if it's too large for the API
    if right_pix.width > 4096 or right_pix.height > 4096:
        del right_pix
        gc.collect()
        scale = 4096 / max(
            (page.rect.width * 0.65) * tile_dpi / 72.0,
            page.rect.height * tile_dpi / 72.0,
        )
        scaled_mat = fitz.Matrix(scale * tile_dpi / 72.0, scale * tile_dpi / 72.0)
        right_pix = page.get_pixmap(matrix=scaled_mat, clip=right_rect, alpha=False)

    right_path = str(output_dir / f"page_{page_num}_tile_right.png")
    right_pix.save(right_path)
    logger.info(f"Page {page_num} tile_right: {right_pix.width}x{right_pix.height}")
    del right_pix
    gc.collect()
    tiles.append(right_path)

    return tiles


def extract_text_blocks_with_fonts(
    page: fitz.Page, page_num: int
) -> List[TextBlock]:
    """Extract ALL text lines with font info — no filtering."""
    text_dict = page.get_text("dict")
    blocks: List[TextBlock] = []
    seen_texts: set = set()

    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        block_bbox = block.get("bbox", (0, 0, 0, 0))

        for line in block.get("lines", []):
            line_text_parts = []
            line_fonts = []
            line_sizes = []

            for span in line.get("spans", []):
                cleaned = _sanitize_text(span.get("text", ""))
                if not cleaned:
                    continue
                line_text_parts.append(cleaned)
                line_fonts.append(span.get("font", "unknown"))
                line_sizes.append(span.get("size", 0.0))

            if not line_text_parts:
                continue

            full_line = " ".join(line_text_parts).strip()
            if not full_line:
                continue

            dedup_key = (full_line, round(block_bbox[0]), round(block_bbox[1]))
            if dedup_key in seen_texts:
                continue
            seen_texts.add(dedup_key)

            line_bbox = line.get("bbox", block_bbox)
            blocks.append(TextBlock(
                text=full_line,
                bbox=(
                    round(line_bbox[0], 2), round(line_bbox[1], 2),
                    round(line_bbox[2], 2), round(line_bbox[3], 2),
                ),
                page=page_num,
                font=line_fonts[0] if line_fonts else "unknown",
                font_size=round(line_sizes[0], 1) if line_sizes else 0.0,
            ))

    logger.info(f"Page {page_num}: {len(blocks)} text lines extracted")
    return blocks


def extract_tables(pdf_path: str) -> List[TableData]:
    """Extract tables from all pages using pdfplumber."""
    tables: List[TableData] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    page_tables = page.extract_tables()
                    for t in page_tables:
                        rows = []
                        for row in t:
                            if not any(row):
                                continue
                            rows.append([
                                _sanitize_text(cell) if cell else ""
                                for cell in row
                            ])
                        if rows:
                            tables.append(TableData(page=i, rows=rows))
                except Exception as e:
                    logger.warning(f"Table extraction failed on page {i}: {e}")
                    continue
    except Exception as e:
        logger.warning(f"pdfplumber failed: {e}")
    return tables


def process_pdf(pdf_path: str, output_dir: Path) -> List[PageResult]:
    """Process a PDF: validate, normalize, render, extract blocks and tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path_str = str(pdf_path)

    validate_pdf(pdf_path_str)

    doc = fitz.open(pdf_path_str)
    try:
        # Check encryption
        if doc.needs_pass or doc.is_encrypted:
            raise PDFValidationError(f"PDF is encrypted/password-protected: {pdf_path_str}")

        if len(doc) == 0:
            raise PDFValidationError(f"PDF has no pages: {pdf_path_str}")

        if len(doc) > MAX_PAGES_PER_PDF:
            raise PDFValidationError(
                f"PDF has {len(doc)} pages (limit: {MAX_PAGES_PER_PDF})"
            )

        _normalize_rotation(doc)
        tables = extract_tables(pdf_path_str)
        logger.info(f"Opened {pdf_path_str}: {len(doc)} pages, {len(tables)} tables")

        tables_by_page: dict = {}
        for t in tables:
            tables_by_page.setdefault(t.page, []).append(t)

        results: List[PageResult] = []
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            page = doc[page_idx]

            image_path = render_page_image(page, output_dir, page_num)
            tile_paths = render_page_tiles(page, output_dir, page_num)
            blocks = extract_text_blocks_with_fonts(page, page_num)
            page_tables = tables_by_page.get(page_num, [])

            full_text = page.get_text()
            images = page.get_images()
            fonts_used = sorted(set(b.font for b in blocks if b.font))

            results.append(PageResult(
                page_number=page_num,
                image_path=image_path,
                tile_paths=tile_paths,
                blocks=blocks,
                tables=page_tables,
                page_width=page.rect.width,
                page_height=page.rect.height,
                fonts_used=fonts_used,
                text_layer_chars=len(full_text),
                has_images=len(images) > 0,
            ))

            if len(full_text) < 200:
                logger.warning(
                    f"Page {page_num}: only {len(full_text)} chars in text layer "
                    f"- CAD-rendered text likely (VLM will handle)"
                )

        return results
    finally:
        doc.close()
