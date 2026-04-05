# VisionOCR Agent — Development Instructions

## Purpose
Dual-engine construction drawing extraction agent that combines PyMuPDF (precise text + bboxes)
with GPT-4.1 Vision (construction-expert understanding) to produce structured, relationship-aware
data for the RAG pipeline.

## Architecture
```
PDF Page
  ├── Engine 1: PyMuPDF ──── text blocks, bboxes, tables, contacts, measurements
  ├── Engine 2: GPT-4.1 Vision ──── page_summary, drawing_type, elements, context
  └── Merger ──► Combined schema ──► MongoDB (drawingVision collection)
```

## User Story
The current OCR system (ocr_attempt_f_api8.py) extracts per-bounding-box text fragments
(median 16 chars). The RAG agent then embeds these fragments, resulting in useless vectors
that only contain drawing titles. The VisionOCR agent solves this by:
1. Extracting text with precise bboxes via PyMuPDF (for highlighting in frontend)
2. Sending the page IMAGE to GPT-4.1 Vision to get a construction-expert description
3. Merging both into a single structured document per drawing

## Key Decisions (from user)
- MongoDB: NEW collection `drawingVision` (do not touch existing `drawing`)
- Frontend: does NOT read from `drawing` collection directly
- Processing: Phase 1 = batch, Phase 2 = real-time API
- Model: GPT-4.1 (first choice), GPT-4.1-mini (fallback)
- Bboxes: VLM must identify element positions (needed for highlight-on-retrieve)
- Trades: Integrated into VLM prompt (replaces separate trade_auto.py calls)
- Test scope: 3 reference PDFs only (A302, A500, A600)

## MongoDB Target Schema
See the `pages[].blocks[]` structure in config.py SCHEMA_EXAMPLE.

## File Structure
```
VisionOCR_Agent/
├── CLAUDE.md
├── config.py                 # All configuration
├── core/
│   ├── __init__.py
│   ├── pdf_processor.py      # PyMuPDF: page images, text blocks, tables
│   ├── vision_analyzer.py    # GPT-4.1 Vision: page-level understanding
│   ├── merger.py             # Combine PyMuPDF + VLM outputs
│   ├── trade_classifier.py   # Trade/CSI (integrated into VLM, standalone fallback)
│   └── extractors.py         # Contacts, measurements, notes detection
├── api/
│   ├── __init__.py
│   └── main.py               # FastAPI (Phase 2)
├── batch/
│   ├── __init__.py
│   └── batch_processor.py    # CLI batch processor (Phase 1)
├── tests/
│   ├── test_pdfs/            # 3 reference PDFs
│   └── test_extraction.py
├── requirements.txt
├── ocr_attempt_f_api8_legacy.py  # Legacy reference (DO NOT MODIFY)
└── trade_auto.py                  # Legacy reference (DO NOT MODIFY)
```

## Development Rules
- NEVER modify legacy files (ocr_attempt_f_api8_legacy.py, trade_auto.py)
- All secrets via env vars or .env file, NEVER hardcoded
- Immutable data structures where possible (frozen dataclasses)
- Functions < 50 lines, files < 400 lines
- Handle errors explicitly at every level
- Log all API calls with token counts and costs
