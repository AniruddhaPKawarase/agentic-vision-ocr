"""
Merger: combines PyMuPDF output (Engine 1) with Vision output (Engine 2)
into the final MongoDB document schema.

Safety: validates input lengths, adds batch_id and schema_version for rollback.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from core.extractors import extract_contacts, extract_measurements, extract_notes
from core.pdf_processor import PageResult
from core.trade_classifier import merge_page_trades
from core.vision_analyzer import VisionResult

logger = logging.getLogger("visionocr.merger")

SCHEMA_VERSION = "1.0"


def _build_page_doc(page_result: PageResult, vision_result: VisionResult) -> Dict:
    """Build a single page entry for the pages[] array."""
    blocks = [
        {
            "text": b.text,
            "bbox": list(b.bbox),
            "page": b.page,
            "font": b.font,
            "font_size": b.font_size,
        }
        for b in page_result.blocks
    ]

    tables = [
        {"page": t.page, "rows": t.rows}
        for t in page_result.tables
    ]

    return {
        "page": page_result.page_number,
        "page_summary": vision_result.page_summary,
        "drawing_type": vision_result.drawing_type,
        "scale": vision_result.scale,
        "sheet_number": vision_result.sheet_number,
        "general_notes": vision_result.general_notes,
        "title_block": vision_result.title_block,
        "blocks": blocks,
        "tables": tables,
        "vision_elements": vision_result.elements,
        "page_width": page_result.page_width,
        "page_height": page_result.page_height,
        "fonts_used": page_result.fonts_used,
        "text_layer_chars": page_result.text_layer_chars,
        "has_images": page_result.has_images,
        "full_extracted_text": vision_result.full_extracted_text,
        "note_sections": vision_result.note_sections if vision_result.note_sections else [],
        "ocr_blocks": [
            {
                "text": ob.text,
                "bbox_pt": list(ob.bbox_pt),
                "confidence": ob.confidence,
                "source": ob.source,
            }
            for ob in (vision_result.ocr_blocks or [])
        ],
        "vision_meta": {
            "model": vision_result.model_used,
            "input_tokens": vision_result.input_tokens,
            "output_tokens": vision_result.output_tokens,
            "cost_usd": vision_result.cost_usd,
            "elapsed_ms": vision_result.elapsed_ms,
            "json_repaired": vision_result.json_repaired,
        },
    }


def _sanitize_mongo_keys(doc: dict) -> dict:
    """Strip keys starting with $ to prevent MongoDB operator injection."""
    sanitized = {}
    for key, value in doc.items():
        if key.startswith("$"):
            continue
        if isinstance(value, dict):
            value = _sanitize_mongo_keys(value)
        sanitized[key] = value
    return sanitized


def merge_to_document(
    pdf_filename: str,
    page_results: List[PageResult],
    vision_results: List[VisionResult],
    drawing_meta: Optional[Dict] = None,
    batch_id: Optional[str] = None,
) -> Dict:
    """Merge all page results into a single MongoDB document."""
    if len(page_results) != len(vision_results):
        raise ValueError(
            f"Length mismatch: {len(page_results)} pages vs "
            f"{len(vision_results)} vision results for {pdf_filename}"
        )

    meta = drawing_meta or {}
    iso_now = datetime.now(timezone.utc).isoformat()

    all_text = " ".join(b.text for pr in page_results for b in pr.blocks)
    all_blocks = [b for pr in page_results for b in pr.blocks]

    contacts = extract_contacts(all_text)
    measurements = extract_measurements(all_text)
    notes = extract_notes(all_blocks)
    trade_info = merge_page_trades(vision_results)

    pages = [
        _build_page_doc(pr, vr)
        for pr, vr in zip(page_results, vision_results)
    ]

    total_cost = sum(vr.cost_usd for vr in vision_results)
    total_input = sum(vr.input_tokens for vr in vision_results)
    total_output = sum(vr.output_tokens for vr in vision_results)

    document = {
        "projectId": meta.get("ProjectId") or meta.get("projectId"),
        "setId": meta.get("SetId") or meta.get("setId"),
        "setName": meta.get("SetName") or meta.get("setName"),
        "tradeId": meta.get("TradeId") or meta.get("tradeId"),
        "setTrade": meta.get("TradeName") or meta.get("setTrade"),
        "drawingId": meta.get("DrawingId") or meta.get("drawingId"),
        "drawingName": meta.get("DrawingName") or meta.get("drawingName"),
        "drawingTitle": meta.get("DrawingTitle") or meta.get("drawingTitle"),
        "s3BucketPath": meta.get("BucketPath") or meta.get("s3BucketPath"),
        "pdfName": pdf_filename.replace(".pdf", ""),
        "extractionType": "comprehensive",
        "sourceFile": pdf_filename,
        "schemaVersion": SCHEMA_VERSION,
        "batchId": batch_id or str(uuid.uuid4()),
        "pages": pages,
        "contacts": contacts,
        "measurements": measurements,
        "notes": [
            {"text": n.text, "bbox": list(n.bbox), "page": n.page}
            for n in notes
        ],
        **trade_info,
        "isDeleted": False,
        "createdAt": iso_now,
        "updatedAt": iso_now,
        "__v": 0,
        "_extraction_meta": {
            "total_pages": len(pages),
            "total_blocks": sum(len(p["blocks"]) for p in pages),
            "total_vision_elements": sum(len(p["vision_elements"]) for p in pages),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_cost_usd": round(total_cost, 6),
            "models_used": list(set(vr.model_used for vr in vision_results)),
            "schema_version": SCHEMA_VERSION,
        },
    }

    document = _sanitize_mongo_keys(document)

    logger.info(
        f"Merged {pdf_filename}: {len(pages)} pages, "
        f"{document['_extraction_meta']['total_blocks']} blocks, "
        f"{document['_extraction_meta']['total_vision_elements']} elements, "
        f"cost=${total_cost:.4f}"
    )

    return document
