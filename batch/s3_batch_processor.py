"""
S3 Batch Processor for VisionOCR Agent.
Downloads PDFs directly from S3, processes through the multi-agent pipeline,
and saves results to MongoDB drawingVision collection + local JSON.

Usage:
    PYTHONPATH=. python -m batch.s3_batch_processor \
        --bucket ifieldsmart \
        --prefix sampleproject0908202218545274/Drawings/pdf0104202614044516/ \
        --project-id 2361 --set-id 5024 \
        --output output/project_2361 \
        --mongodb
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    BASE_DIR,
    MAX_COST_PER_BATCH,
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
logger = logging.getLogger("visionocr.s3batch")

CHECKPOINT_FILE = "batch_state.json"


def _load_checkpoint(output_dir: Path) -> dict:
    cp = output_dir / CHECKPOINT_FILE
    if cp.exists():
        with open(cp, "r") as f:
            return json.load(f)
    return {"completed": {}, "failed": {}}


def _save_checkpoint(output_dir: Path, state: dict) -> None:
    with open(output_dir / CHECKPOINT_FILE, "w") as f:
        json.dump(state, f, indent=2)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_document_from_states(pdf_filename, page_results, states, drawing_meta, batch_id):
    """Build MongoDB document from pipeline ExtractionStates."""
    from datetime import datetime, timezone
    from core.extractors import extract_contacts, extract_measurements

    meta = drawing_meta or {}
    iso_now = datetime.now(timezone.utc).isoformat()

    pages = []
    all_text_parts = []
    total_cost = 0.0
    total_input = 0
    total_output = 0

    for pr, state in zip(page_results, states):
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

    # Merge trades/CSI
    seen_t, seen_c = set(), set()
    unique_trades = {str(i): t for i, t in enumerate(
        t for s in states for t in s.trades
        if t.lower() not in seen_t and not seen_t.add(t.lower())
    )}
    unique_csi = {str(i): c for i, c in enumerate(
        c for s in states for c in s.csi_divisions
        if c.lower() not in seen_c and not seen_c.add(c.lower())
    )}

    full_text = " ".join(all_text_parts)
    contacts = extract_contacts(full_text)
    measurements = extract_measurements(full_text)

    return {
        "projectId": meta.get("projectId"),
        "setId": meta.get("setId"),
        "setName": meta.get("setName"),
        "tradeId": meta.get("tradeId"),
        "setTrade": meta.get("setTrade"),
        "drawingId": meta.get("drawingId"),
        "drawingName": meta.get("drawingName"),
        "drawingTitle": meta.get("drawingTitle"),
        "s3BucketPath": meta.get("s3BucketPath"),
        "pdfName": pdf_filename.replace(".pdf", ""),
        "extractionType": "comprehensive_multi_agent",
        "sourceFile": pdf_filename,
        "schemaVersion": "2.0",
        "batchId": batch_id,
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


def list_s3_pdfs(s3_client, bucket: str, prefix: str) -> list:
    """List all PDF files under an S3 prefix."""
    paginator = s3_client.get_paginator("list_objects_v2")
    pdfs = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith(".pdf"):
                pdfs.append({
                    "key": obj["Key"],
                    "name": obj["Key"].split("/")[-1],
                    "size_mb": round(obj["Size"] / 1024 / 1024, 2),
                })
    return sorted(pdfs, key=lambda x: x["name"])


def download_from_s3(s3_client, bucket: str, key: str, local_path: str) -> None:
    """Download a single file from S3."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    s3_client.download_file(bucket, key, local_path)


def main():
    parser = argparse.ArgumentParser(description="VisionOCR S3 Batch Processor")
    parser.add_argument("--bucket", default="ifieldsmart")
    parser.add_argument("--prefix", required=True, help="S3 prefix for PDF folder")
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--set-id", type=int, required=True)
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--mongodb", action="store_true")
    parser.add_argument("--yes", "-y", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aws-key", default=None)
    parser.add_argument("--aws-secret", default=None)
    args = parser.parse_args()

    validate_config()

    # S3 client
    s3_kwargs = {"region_name": "us-east-1"}
    if args.aws_key and args.aws_secret:
        s3_kwargs["aws_access_key_id"] = args.aws_key
        s3_kwargs["aws_secret_access_key"] = args.aws_secret
    else:
        s3_kwargs["aws_access_key_id"] = os.getenv("AWS_ACCESS_KEY_ID", "")
        s3_kwargs["aws_secret_access_key"] = os.getenv("AWS_SECRET_ACCESS_KEY", "")

    s3_client = boto3.client("s3", **s3_kwargs)

    output_dir = Path(args.output) if args.output else BASE_DIR / "output" / f"project_{args.project_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # List PDFs
    pdfs = list_s3_pdfs(s3_client, args.bucket, args.prefix)
    if not pdfs:
        print(f"ERROR: No PDFs found at s3://{args.bucket}/{args.prefix}")
        sys.exit(1)

    checkpoint = _load_checkpoint(output_dir) if args.resume else {"completed": {}, "failed": {}}
    skip_count = len(checkpoint["completed"])

    # Display
    print("=" * 70)
    print("VisionOCR Agent — S3 Batch Processor")
    print("=" * 70)
    print(f"S3:        s3://{args.bucket}/{args.prefix}")
    print(f"Project:   {args.project_id}, Set: {args.set_id}")
    print(f"Output:    {output_dir}")
    print(f"MongoDB:   {'Yes -> ' + VISION_COLLECTION if args.mongodb else 'No'}")
    print(f"Budget:    ${MAX_COST_PER_BATCH:.2f} max")
    print(f"\nTotal PDFs: {len(pdfs)}")
    print("-" * 70)

    total_size = 0
    for i, p in enumerate(pdfs, 1):
        total_size += p["size_mb"]
        status = " [DONE]" if p["name"] in checkpoint["completed"] else ""
        print(f"  {i:3d}. {p['name'][:58]:<60s} {p['size_mb']:>6.2f} MB{status}")

    remaining = len(pdfs) - skip_count
    print("-" * 70)
    print(f"  Total: {len(pdfs)} files ({remaining} remaining), {total_size:.1f} MB")
    print(f"  Estimated cost: ${remaining * 0.05:.2f} (at ~$0.05/page)")
    print("=" * 70)

    if not args.yes:
        resp = input(f"\nStart extraction for {remaining} files? (y/N): ").strip().lower()
        if resp != "y":
            print("Cancelled.")
            sys.exit(0)

    batch_id = str(uuid.uuid4())
    total_cost = 0.0
    total_start = time.perf_counter()
    success = 0
    failed = []

    # MongoDB client (reuse for all files)
    mongo_client = None
    if args.mongodb and MONGODB_URI:
        from pymongo import MongoClient
        mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=15000)

    for i, pdf_info in enumerate(pdfs, 1):
        if args.resume and pdf_info["name"] in checkpoint["completed"]:
            continue

        if total_cost >= MAX_COST_PER_BATCH:
            print(f"\nCOST CEILING: ${total_cost:.4f} >= ${MAX_COST_PER_BATCH}")
            break

        print(f"\n[{i}/{len(pdfs)}] Processing: {pdf_info['name']}")

        # Download from S3 to temp
        temp_pdf = Path(tempfile.mktemp(suffix=".pdf", prefix="visionocr_"))
        work_dir = TEMP_DIR / pdf_info["name"].replace(".pdf", "").replace(" ", "_")

        try:
            download_from_s3(s3_client, args.bucket, pdf_info["key"], str(temp_pdf))
            logger.info(f"Downloaded {pdf_info['key']} ({pdf_info['size_mb']} MB)")

            # Process through pipeline
            page_results = process_pdf(str(temp_pdf), work_dir)
            logger.info(f"PyMuPDF: {len(page_results)} pages")

            all_states = []
            for pr in page_results:
                print(f"  Page {pr.page_number}/{len(page_results)}:")
                state = run_extraction_pipeline(pr)
                all_states.append(state)

            # Build document
            drawing_meta = {
                "projectId": args.project_id,
                "setId": args.set_id,
                "s3BucketPath": "/".join(pdf_info["key"].split("/")[:-1]),
            }

            content_hash = _file_hash(temp_pdf)
            document = _build_document_from_states(
                pdf_info["name"], page_results, all_states, drawing_meta, batch_id
            )
            document["_content_hash"] = content_hash

            # Save JSON
            json_name = pdf_info["name"].replace(".pdf", ".json")
            json_path = output_dir / json_name
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(document, f, ensure_ascii=False, indent=2, default=str)

            # Save to MongoDB (upsert)
            if mongo_client:
                db = mongo_client[MONGO_DB]
                coll = db[VISION_COLLECTION]
                filter_key = {
                    "sourceFile": document["sourceFile"],
                    "projectId": document["projectId"],
                }
                coll.replace_one(filter_key, document, upsert=True)
                logger.info(f"MongoDB: upserted to {VISION_COLLECTION}")

            page_cost = document["_extraction_meta"]["total_cost_usd"]
            total_cost += page_cost
            success += 1

            meta = document["_extraction_meta"]
            print(f"  Blocks: {meta['total_blocks']}, "
                  f"Elements: {meta['total_vision_elements']}, "
                  f"Coverage: {meta['avg_coverage']}%, "
                  f"Cost: ${page_cost:.4f}")

            checkpoint["completed"][pdf_info["name"]] = {
                "cost": page_cost,
                "blocks": meta["total_blocks"],
                "coverage": meta["avg_coverage"],
            }
            _save_checkpoint(output_dir, checkpoint)

        except PDFValidationError as e:
            logger.warning(f"SKIPPED: {pdf_info['name']}: {e}")
            checkpoint["failed"][pdf_info["name"]] = str(e)
            _save_checkpoint(output_dir, checkpoint)

        except KeyboardInterrupt:
            print(f"\nInterrupted at {i}/{len(pdfs)}.")
            _save_checkpoint(output_dir, checkpoint)
            break

        except Exception as e:
            logger.error(f"FAILED: {pdf_info['name']}: {type(e).__name__}: {e}")
            failed.append((pdf_info["name"], str(e)))
            checkpoint["failed"][pdf_info["name"]] = str(e)
            _save_checkpoint(output_dir, checkpoint)

        finally:
            # Cleanup temp files
            if temp_pdf.exists():
                temp_pdf.unlink()
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)

    if mongo_client:
        mongo_client.close()

    total_time = time.perf_counter() - total_start

    print(f"\n{'#'*70}")
    print(f"S3 BATCH COMPLETE (batch_id: {batch_id[:8]}...)")
    print(f"{'#'*70}")
    print(f"  Success:  {success}/{len(pdfs)}")
    print(f"  Failed:   {len(failed)}")
    print(f"  Time:     {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Cost:     ${total_cost:.4f}")
    print(f"  Output:   {output_dir}")
    if args.mongodb:
        print(f"  MongoDB:  {MONGO_DB}.{VISION_COLLECTION} ({success} docs)")

    if failed:
        print(f"\n  FAILED:")
        for name, err in failed:
            print(f"    - {name}: {err}")

    print(f"{'#'*70}")


if __name__ == "__main__":
    main()
