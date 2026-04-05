"""
Interactive batch processor for VisionOCR Agent.

Usage:
    python -m batch.batch_processor <folder_path> [--output <dir>] [--mongodb] [--yes] [--resume]

Hardened for production:
- Temp file cleanup after each PDF
- Cost ceiling enforcement
- Checkpoint/resume on failure
- Idempotent MongoDB upsert (no duplicates)
- --yes flag for non-interactive runs
"""

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    BASE_DIR,
    MAX_COST_PER_BATCH,
    MAX_COST_PER_PDF,
    MONGODB_URI,
    MONGO_DB,
    TEMP_DIR,
    VISION_COLLECTION,
    validate_config,
)
from core.pdf_processor import PDFValidationError, process_pdf
from core.pipeline import run_extraction_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("visionocr.batch")

CHECKPOINT_FILE = "batch_state.json"


def _file_hash(path: Path) -> str:
    """SHA-256 hash of a file for deduplication."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_checkpoint(output_dir: Path) -> dict:
    """Load checkpoint state from previous run."""
    cp_path = output_dir / CHECKPOINT_FILE
    if cp_path.exists():
        with open(cp_path, "r") as f:
            return json.load(f)
    return {"completed": {}, "failed": {}}


def _save_checkpoint(output_dir: Path, state: dict) -> None:
    """Save checkpoint state for resume."""
    cp_path = output_dir / CHECKPOINT_FILE
    with open(cp_path, "w") as f:
        json.dump(state, f, indent=2)


def process_single_pdf(
    pdf_path: Path,
    output_dir: Path,
    batch_id: str,
    drawing_meta: dict = None,
    save_mongodb: bool = False,
) -> dict:
    """Process one PDF. Cleans up temp files after completion."""
    pdf_name = pdf_path.name
    work_dir = TEMP_DIR / pdf_name.replace(".pdf", "").replace(" ", "_")
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Engine 1: PyMuPDF
        start = time.perf_counter()
        page_results = process_pdf(str(pdf_path), work_dir)
        pymupdf_ms = int((time.perf_counter() - start) * 1000)
        logger.info(f"PyMuPDF: {len(page_results)} pages in {pymupdf_ms}ms")

        # Multi-Agent Pipeline with back-propagation (per page)
        all_states = []
        for pr in page_results:
            print(f"\n  Page {pr.page_number}/{len(page_results)}:")
            state = run_extraction_pipeline(pr)
            all_states.append(state)

        # Build output document from pipeline states
        content_hash = _file_hash(pdf_path)
        document = _build_document_from_states(
            pdf_name, page_results, all_states, drawing_meta, batch_id
        )
        document["_content_hash"] = content_hash

        # Save JSON
        json_filename = pdf_name.replace(".pdf", ".json")
        json_path = output_dir / json_filename
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(document, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"Saved: {json_path}")

        # MongoDB (idempotent upsert)
        if save_mongodb and MONGODB_URI:
            try:
                from pymongo import MongoClient
                client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=15000)
                db = client[MONGO_DB]
                coll = db[VISION_COLLECTION]
                filter_key = {"sourceFile": document["sourceFile"]}
                if document.get("projectId"):
                    filter_key["projectId"] = document["projectId"]
                result = coll.replace_one(filter_key, document, upsert=True)
                action = "updated" if result.matched_count > 0 else "inserted"
                logger.info(f"MongoDB: {action} in {VISION_COLLECTION}")
                client.close()
            except Exception as e:
                logger.error(f"MongoDB upsert failed: {type(e).__name__}")

        return document

    finally:
        # Always clean up temp files
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.debug(f"Cleaned up temp: {work_dir}")


def _build_document_from_states(
    pdf_filename: str,
    page_results: list,
    states: list,
    drawing_meta: dict = None,
    batch_id: str = None,
) -> dict:
    """Build MongoDB document from pipeline ExtractionStates."""
    from datetime import datetime, timezone
    from core.extractors import extract_contacts, extract_measurements, extract_notes
    from core.pdf_processor import TextBlock

    meta = drawing_meta or {}
    iso_now = datetime.now(timezone.utc).isoformat()

    pages = []
    all_text_parts = []
    total_cost = 0.0
    total_input = 0
    total_output = 0

    for pr, state in zip(page_results, states):
        # Build blocks list (fitz + OCR blocks from all agents)
        blocks = [
            {
                "text": b.text,
                "bbox_pt": list(b.bbox_pt),
                "bbox_px": list(b.bbox_px),
                "confidence": b.confidence,
                "source": b.source,
                "agent": b.agent_name,
                "attempt": b.attempt,
                "category": b.category,
                "lines_merged": b.lines_merged,
            }
            for b in state.blocks
        ]

        all_text_parts.extend(b.text for b in state.blocks)

        pages.append({
            "page": pr.page_number,
            "page_summary": state.page_summary,
            "drawing_type": state.drawing_type,
            "scale": state.scale,
            "sheet_number": state.sheet_number,
            "general_notes": state.general_notes,
            "key_notes": state.key_notes,
            "title_block": state.title_block,
            "blocks": blocks,
            "tables": [{"page": t.page, "rows": t.rows} for t in pr.tables],
            "vision_elements": state.elements,
            "extraction_coverage": state.extraction_coverage,
            "remaining_gaps": state.gaps,
            "attempts_used": state.attempt,
            "page_width": pr.page_width,
            "page_height": pr.page_height,
            "fonts_used": pr.fonts_used,
            "text_layer_chars": pr.text_layer_chars,
        })

        total_cost += state.total_cost_usd
        total_input += state.total_input_tokens
        total_output += state.total_output_tokens

    # Merge trades/CSI from all pages
    all_trades = []
    all_csi = []
    for s in states:
        all_trades.extend(s.trades)
        all_csi.extend(s.csi_divisions)

    seen_t = set()
    unique_trades = {str(i): t for i, t in enumerate(
        t for t in all_trades if t.lower() not in seen_t and not seen_t.add(t.lower())
    )}
    seen_c = set()
    unique_csi = {str(i): c for i, c in enumerate(
        c for c in all_csi if c.lower() not in seen_c and not seen_c.add(c.lower())
    )}

    # Contacts/measurements from all text
    full_text = " ".join(all_text_parts)
    contacts = extract_contacts(full_text)
    measurements = extract_measurements(full_text)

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
        "extractionType": "comprehensive_multi_agent",
        "sourceFile": pdf_filename,
        "schemaVersion": "2.0",
        "batchId": batch_id or str(uuid.uuid4()),
        "pages": pages,
        "contacts": contacts,
        "measurements": measurements,
        "trade": unique_trades.get("0"),
        "trades": unique_trades,
        "csi_division": unique_csi,
        "tradeProcessed": True,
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
            "avg_coverage": round(
                sum(s.extraction_coverage for s in states) / max(len(states), 1), 1
            ),
            "models_used": list(set(s.model_used for s in states if s.model_used)),
            "pipeline_version": "2.0_multi_agent",
            "max_attempts": max(s.attempt for s in states),
        },
    }

    return document


def print_summary(document: dict, index: int, total: int) -> None:
    """Print extraction summary for one PDF."""
    meta = document.get("_extraction_meta", {})
    source = document.get("sourceFile", "unknown")
    print(f"\n  [{index}/{total}] {source}")
    print(f"    Blocks: {meta.get('total_blocks', 0)}, "
          f"Elements: {meta.get('total_vision_elements', 0)}, "
          f"Coverage: {meta.get('avg_coverage', 0)}%, "
          f"Attempts: {meta.get('max_attempts', 1)}, "
          f"Cost: ${meta.get('total_cost_usd', 0):.4f}")
    print(f"    Trades: {document.get('trades', {})}")

    for page in document.get("pages", []):
        coverage = page.get("extraction_coverage", 0)
        gaps = page.get("remaining_gaps", [])
        ptype = page.get("drawing_type", "unknown")
        summary = page.get("page_summary", "")[:100]
        icon = "✅" if coverage >= 95 else "⚠️"
        print(f"    {icon} Page {page['page']}: [{ptype}] {coverage}% | {summary}...")
        if gaps:
            for g in gaps:
                print(f"       Gap: {g}")


def main():
    parser = argparse.ArgumentParser(description="VisionOCR Interactive Batch Processor")
    parser.add_argument("folder", nargs="?", default=None)
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--mongodb", action="store_true")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    validate_config()

    pdf_dir = Path(args.folder) if args.folder else BASE_DIR / "Mechanical"
    if not pdf_dir.exists():
        print(f"ERROR: Folder not found: {pdf_dir}")
        sys.exit(1)

    output_dir = Path(args.output) if args.output else BASE_DIR / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"ERROR: No PDF files found in {pdf_dir}")
        sys.exit(1)

    # Checkpoint
    checkpoint = _load_checkpoint(output_dir) if args.resume else {"completed": {}, "failed": {}}
    skip_count = len(checkpoint["completed"])

    # Display
    print("=" * 70)
    print("VisionOCR Agent - Interactive Batch Processor")
    print("=" * 70)
    print(f"Input:   {pdf_dir}")
    print(f"Output:  {output_dir}")
    print(f"MongoDB: {'Yes -> ' + VISION_COLLECTION if args.mongodb else 'No'}")
    print(f"Resume:  {skip_count} files already completed" if args.resume else "")
    print(f"Budget:  ${MAX_COST_PER_BATCH:.2f} max")
    print(f"\nTotal PDF files: {len(pdfs)}")
    print("-" * 70)

    total_size = 0
    for i, pdf in enumerate(pdfs, 1):
        size_kb = pdf.stat().st_size / 1024
        total_size += size_kb
        status = " [DONE]" if pdf.name in checkpoint["completed"] else ""
        print(f"  {i:3d}. {pdf.name[:55]:<57s} {size_kb:>8.1f} KB{status}")

    remaining = len(pdfs) - skip_count
    print("-" * 70)
    print(f"  Total: {len(pdfs)} files ({remaining} remaining), {total_size / 1024:.1f} MB")
    print(f"  Estimated cost: ${remaining * 0.025:.2f}")
    print("=" * 70)

    if not args.yes:
        response = input(f"\nStart extraction for {remaining} files? (y/N): ").strip().lower()
        if response != "y":
            print("Cancelled.")
            sys.exit(0)

    batch_id = str(uuid.uuid4())
    total_cost = 0.0
    total_start = time.perf_counter()
    success = 0
    failed = []

    for i, pdf_path in enumerate(pdfs, 1):
        if args.resume and pdf_path.name in checkpoint["completed"]:
            continue

        # Cost ceiling check
        if total_cost >= MAX_COST_PER_BATCH:
            print(f"\nCOST CEILING REACHED: ${total_cost:.4f} >= ${MAX_COST_PER_BATCH}")
            break

        print(f"\n[{i}/{len(pdfs)}] Processing: {pdf_path.name}")

        try:
            doc = process_single_pdf(
                pdf_path, output_dir=output_dir,
                batch_id=batch_id, save_mongodb=args.mongodb,
            )
            print_summary(doc, i, len(pdfs))
            page_cost = doc.get("_extraction_meta", {}).get("total_cost_usd", 0)
            total_cost += page_cost
            success += 1

            checkpoint["completed"][pdf_path.name] = {
                "cost": page_cost,
                "elements": doc.get("_extraction_meta", {}).get("total_vision_elements", 0),
            }
            _save_checkpoint(output_dir, checkpoint)

        except PDFValidationError as e:
            logger.warning(f"SKIPPED (validation): {pdf_path.name}: {e}")
            checkpoint["failed"][pdf_path.name] = str(e)
            _save_checkpoint(output_dir, checkpoint)
            continue

        except KeyboardInterrupt:
            print(f"\nInterrupted at file {i}/{len(pdfs)}.")
            _save_checkpoint(output_dir, checkpoint)
            if not args.yes:
                cont = input("Continue? (y/N): ").strip().lower()
                if cont != "y":
                    break
            else:
                break

        except Exception as e:
            logger.error(f"FAILED: {pdf_path.name}: {type(e).__name__}: {e}")
            failed.append((pdf_path.name, str(e)))
            checkpoint["failed"][pdf_path.name] = str(e)
            _save_checkpoint(output_dir, checkpoint)

    total_time = time.perf_counter() - total_start

    print(f"\n{'#'*70}")
    print(f"BATCH COMPLETE (batch_id: {batch_id[:8]}...)")
    print(f"{'#'*70}")
    print(f"  Success: {success}/{len(pdfs)}")
    print(f"  Failed:  {len(failed)}")
    print(f"  Skipped: {skip_count}" if args.resume else "")
    print(f"  Time:    {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Cost:    ${total_cost:.4f}")
    print(f"  Output:  {output_dir}")

    if failed:
        print(f"\n  FAILED FILES:")
        for name, err in failed:
            print(f"    - {name}: {err}")

    print(f"{'#'*70}")


if __name__ == "__main__":
    main()
