"""
Engine 2: GPT-4.1 Vision-based page analyzer.

TWO-PASS approach:
  Pass 1 (OCR): Extract ALL text visible on the page — complete, verbatim
  Pass 2 (Analysis): Structured construction expert analysis

This ensures no text is missed (even vector-rendered text invisible to PyMuPDF),
while still getting expert-level structured analysis.
"""

import base64
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from config import (
    MAX_RETRIES,
    OPENAI_API_KEY,
    PAGE_TIMEOUT_SECONDS,
    RETRY_BASE_DELAY,
    VISION_MAX_TOKENS,
    VISION_MODEL,
    VISION_MODEL_FALLBACK,
    VISION_TEMPERATURE,
)

logger = logging.getLogger("visionocr.vision")

_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# ── Pass 1: Full OCR extraction ────────────────────────────────────────

OCR_PROMPT = """You are an expert OCR system for construction drawings. Your job is to extract
EVERY piece of text visible on this drawing page with 100% accuracy.

CRITICAL RULES:
1. Read ALL text on the page — title block, notes, key notes, schedules, tables, labels,
   dimensions, annotations, grid labels, room names, equipment tags, EVERYTHING.
2. For tables and note sections: transcribe the COMPLETE text line by line. Do NOT summarize.
3. Include text that appears small, rotated, or in margins.
4. Preserve the original formatting where possible (numbered lists, lettered items).
5. If text is partially illegible, include your best reading with [?] for uncertain parts.

Return a JSON object:
{
  "full_text": "ALL text on the page transcribed completely, section by section.
    Use \\n for line breaks. Include section headers like GENERAL NOTES:, KEY NOTES:, etc.
    For numbered note lists, include EVERY numbered item — do not stop at 20 if there are 30+.",
  "tables": [
    {
      "title": "Table title if visible",
      "content": "Full table content transcribed row by row"
    }
  ],
  "note_sections": [
    {
      "title": "MECHANICAL KEY NOTES",
      "content": "Complete verbatim text of this note section. EVERY SINGLE ITEM.
        If there are 30 numbered key notes, include all 30. Do NOT stop early."
    }
  ]
}

CRITICAL: Construction key notes often have 20-40 items. You MUST transcribe ALL of them.
The LAST few items are often the most important (XVENT specifications, special terminations,
coordination requirements). NEVER stop a numbered list before reaching the final item.
DO NOT skip any text. DO NOT summarize. Transcribe EVERYTHING verbatim."""


# ── Pass 2: Structured analysis ────────────────────────────────────────

ANALYSIS_PROMPT = """You are a senior construction document reviewer with 30+ years of experience.

Analyze this construction drawing page and the extracted text below to provide structured analysis.

EXTRACTED TEXT FROM THIS PAGE:
{extracted_text}

Return a JSON object:
{{
  "page_summary": "2-3 sentence description of what this drawing shows",
  "drawing_type": "One of: floor_plan, reflected_ceiling_plan, elevation, section, detail,
    schedule, cover_sheet, site_plan, demolition_plan, enlarged_plan, diagram, legend,
    riser_diagram, unit_plan, roof_plan",
  "scale": "Drawing scale or null",
  "sheet_number": "Sheet number or null",
  "elements": [
    {{
      "type": "structural_member|fixture|equipment|annotation|dimension|grid_line|
        section_cut|detail_callout|room_label|material_indication|symbol|schedule_entry|
        note|title_block_info|revision|duct|pipe|diffuser|thermostat|valve|damper",
      "text": "Exact text of this element",
      "context": "What this means — relationships, references, purpose",
      "trade": "Architecture|Electrical|Plumbing|Mechanical|HVAC|Fire Protection|Structural",
      "csi_division": "XX - Division Name"
    }}
  ],
  "title_block": {{
    "project_name": "", "sheet_title": "", "sheet_number": "",
    "architect": "", "date": "", "revision": "", "scale": ""
  }},
  "trades": ["List of all trades on this page"],
  "csi_divisions": ["List of all CSI divisions"]
}}

Keep elements under 50. Group similar items. Focus on relationships and context."""


@dataclass(frozen=True)
class VisionResult:
    page_summary: str
    drawing_type: str
    scale: Optional[str]
    sheet_number: Optional[str]
    elements: List[Dict]
    general_notes: str
    title_block: Dict
    trades: List[str]
    csi_divisions: List[str]
    model_used: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    elapsed_ms: int
    json_repaired: bool = False
    full_extracted_text: str = ""
    note_sections: List[Dict] = field(default_factory=list)
    ocr_blocks: list = field(default_factory=list)


_PRICING = {
    "gpt-4.1":      {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-4o":       {"input": 2.50, "output": 10.00},
    "gpt-4o-mini":  {"input": 0.15, "output": 0.60},
}


def _compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in _PRICING:
        logger.warning(f"Unknown model for pricing: {model}, using gpt-4.1 rates")
    prices = _PRICING.get(model, _PRICING["gpt-4.1"])
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError))


def _parse_json_response(raw: str) -> tuple:
    """Parse JSON from VLM response. Returns (dict, was_repaired)."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        inner = "\n".join(lines[1:-1]) if len(lines) > 2 else cleaned
        cleaned = inner.strip()

    try:
        return json.loads(cleaned), False
    except json.JSONDecodeError:
        repaired = cleaned
        last_good = max(
            repaired.rfind(","), repaired.rfind("}"), repaired.rfind("]")
        )
        if last_good > len(repaired) // 2:
            repaired = repaired[:last_good]

        open_brackets = repaired.count("[") - repaired.count("]")
        open_braces = repaired.count("{") - repaired.count("}")
        repaired += "]" * max(0, open_brackets)
        repaired += "}" * max(0, open_braces)

        try:
            return json.loads(repaired), True
        except json.JSONDecodeError:
            logger.error("JSON repair failed")
            return {}, True


def _call_with_retry(messages: list, model: str, max_tokens: int = None) -> tuple:
    """Make Vision API call with retry + model fallback. Returns (response, model_used)."""
    tokens = max_tokens or VISION_MAX_TOKENS
    models = [model, VISION_MODEL_FALLBACK] if model != VISION_MODEL_FALLBACK else [model]

    for m in models:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = _client.chat.completions.create(
                    model=m,
                    messages=messages,
                    max_tokens=tokens,
                    temperature=VISION_TEMPERATURE,
                    timeout=PAGE_TIMEOUT_SECONDS,
                    response_format={"type": "json_object"},
                )
                return response, m

            except AuthenticationError:
                logger.error("Authentication failed — check OPENAI_API_KEY")
                raise

            except Exception as e:
                if _is_retryable(e) and attempt < MAX_RETRIES:
                    delay = RETRY_BASE_DELAY * (2 ** (attempt - 1)) + random.uniform(0, 1)
                    logger.warning(
                        f"{type(e).__name__} on {m} (attempt {attempt}/{MAX_RETRIES}), "
                        f"retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)
                else:
                    logger.warning(f"{type(e).__name__} on {m}, trying next model")
                    break

    raise RuntimeError("All models and retries exhausted")


def _make_empty_result(page_num: int, error_msg: str) -> VisionResult:
    return VisionResult(
        page_summary=f"Vision analysis failed: {error_msg}",
        drawing_type="unknown", scale=None, sheet_number=None,
        elements=[], general_notes="", title_block={},
        trades=[], csi_divisions=[],
        model_used="none", input_tokens=0, output_tokens=0,
        cost_usd=0.0, elapsed_ms=0,
    )


def analyze_page(
    image_path: str,
    page_num: int,
    tile_paths: list = None,
    fitz_blocks: list = None,
    page_width_pt: float = None,
    page_height_pt: float = None,
) -> VisionResult:
    """Two-pass analysis: Three-tier OCR (Tesseract) + VLM structured analysis.

    Args:
        image_path: Overview image of the page
        page_num: Page number
        tile_paths: High-res tile crops for large drawings
        fitz_blocks: TextBlock list from PyMuPDF (for garbled detection + dedup)
        page_width_pt: Page width in PDF points
        page_height_pt: Page height in PDF points
    """
    if not _client:
        return _make_empty_result(page_num, "OpenAI client not initialized")

    b64_image = _encode_image(image_path)
    start = time.perf_counter()
    total_input = 0
    total_output = 0
    model_used = VISION_MODEL

    try:
        # ── Pass 1: Three-tier OCR extraction ───────────────────────────
        # Uses Tesseract with garbled detection + zone merge (from Claude Web V4)
        # Falls back to VLM OCR if Tesseract not available
        from core.ocr_engine import is_available as tesseract_available, run_three_tier_ocr
        ocr_repaired = False
        note_sections = []
        ocr_extra_blocks = []

        if tesseract_available():
            # Import fitz blocks from the caller via a lightweight wrapper
            # The fitz_blocks are passed separately for the three-tier pipeline
            ocr_extra_blocks = run_three_tier_ocr(
                image_path=image_path,
                tile_paths=tile_paths or [],
                fitz_blocks=fitz_blocks or [],
                page_width_pt=page_width_pt or 0,
                page_height_pt=page_height_pt or 0,
                page_num=page_num,
            )
            full_text = "\n".join(b.text for b in ocr_extra_blocks)
            logger.info(
                f"Page {page_num} Pass 1 (Three-tier OCR): "
                f"{len(full_text)} chars, {len(ocr_extra_blocks)} blocks"
            )
        else:
            # Fallback: VLM OCR pass
            image_content = [
                {"type": "text", "text": f"Extract ALL text from this construction drawing page {page_num}. Transcribe everything completely."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}", "detail": "high"}},
            ]
            ocr_messages = [{"role": "system", "content": OCR_PROMPT}, {"role": "user", "content": image_content}]
            ocr_response, ocr_model = _call_with_retry(ocr_messages, VISION_MODEL)
            total_input += ocr_response.usage.prompt_tokens
            total_output += ocr_response.usage.completion_tokens
            model_used = ocr_model
            ocr_data, ocr_repaired = _parse_json_response(ocr_response.choices[0].message.content)
            full_text = ocr_data.get("full_text", "")
            note_sections = ocr_data.get("note_sections", [])
            logger.info(f"Page {page_num} Pass 1 (VLM OCR): {len(full_text)} chars")

        # Combine all text for Pass 2
        all_notes = full_text
        for ns in note_sections:
            content = ns.get("content", "")
            if content and content not in all_notes:
                all_notes += f"\n\n{ns.get('title', '')}\n{content}"

        # ── Pass 2: Structured analysis ─────────────────────────────────
        analysis_prompt = ANALYSIS_PROMPT.format(extracted_text=all_notes[:12000])
        analysis_messages = [
            {"role": "system", "content": analysis_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Analyze this construction drawing page {page_num} using the extracted text above."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}", "detail": "high"}},
                ],
            },
        ]

        analysis_response, analysis_model = _call_with_retry(
            analysis_messages, VISION_MODEL, max_tokens=4096
        )
        total_input += analysis_response.usage.prompt_tokens
        total_output += analysis_response.usage.completion_tokens

        analysis_data, analysis_repaired = _parse_json_response(
            analysis_response.choices[0].message.content
        )

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        cost = _compute_cost(model_used, total_input, total_output)

        logger.info(
            f"Page {page_num} Pass 2 (Analysis): "
            f"elements={len(analysis_data.get('elements', []))}, "
            f"total_tokens={total_input}+{total_output}, "
            f"cost=${cost:.4f}, time={elapsed_ms}ms"
        )

        return VisionResult(
            page_summary=analysis_data.get("page_summary", ""),
            drawing_type=analysis_data.get("drawing_type", "unknown"),
            scale=analysis_data.get("scale"),
            sheet_number=analysis_data.get("sheet_number"),
            elements=analysis_data.get("elements", []),
            general_notes=all_notes,
            title_block=analysis_data.get("title_block", {}),
            trades=analysis_data.get("trades", []),
            csi_divisions=analysis_data.get("csi_divisions", []),
            model_used=model_used,
            input_tokens=total_input,
            output_tokens=total_output,
            cost_usd=cost,
            elapsed_ms=elapsed_ms,
            json_repaired=ocr_repaired or analysis_repaired,
            full_extracted_text=full_text,
            note_sections=note_sections,
            ocr_blocks=ocr_extra_blocks,
        )

    except AuthenticationError:
        return _make_empty_result(page_num, "Authentication failed")
    except Exception as e:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.error(f"Page {page_num}: {type(e).__name__} after {elapsed_ms}ms")
        return _make_empty_result(page_num, str(type(e).__name__))
