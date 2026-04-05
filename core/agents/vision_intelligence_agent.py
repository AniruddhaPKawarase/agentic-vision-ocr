"""
Agent 3: Vision Intelligence Agent
30+ year expertise in construction document interpretation.

Uses GPT-4.1 Vision to:
1. Provide structured analysis (drawing type, elements, trades, CSI)
2. Read text that OCR may have missed (unusual fonts, overlapping text)
3. Understand RELATIONSHIPS between elements (dimensions -> components)
4. Transcribe general notes and key notes completely

Receives all previously extracted text as context to avoid redundant work.
"""

import base64
import json
import logging
import random
import time
from typing import Dict, List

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
from core.agents.base import AgentResult, BaseAgent, ExtractionState

logger = logging.getLogger("visionocr.agents.vision")

_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

_PRICING = {
    "gpt-4.1":      {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
}


def _compute_cost(model: str, inp: int, out: int) -> float:
    p = _PRICING.get(model, _PRICING["gpt-4.1"])
    return (inp * p["input"] + out * p["output"]) / 1_000_000


def _encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError))


def _build_analysis_prompt(extracted_text: str, gaps: List[str], attempt: int) -> str:
    gap_section = ""
    if gaps and attempt > 1:
        gap_section = (
            f"\n\nPREVIOUS EXTRACTION GAPS (attempt {attempt} -- focus on these):\n"
            + "\n".join(f"- {g}" for g in gaps)
            + "\n\nPay special attention to the gaps above. "
            "Extract any text or information related to these missing areas."
        )

    return f"""You are a senior construction document reviewer with 30+ years of experience.

PREVIOUSLY EXTRACTED TEXT FROM THIS PAGE (by OCR agents):
{extracted_text[:10000]}
{gap_section}

Analyze the drawing image AND the extracted text to provide structured analysis.
Return a JSON object:
{{
  "page_summary": "2-3 sentence expert description",
  "drawing_type": "floor_plan|reflected_ceiling_plan|elevation|section|detail|schedule|cover_sheet|site_plan|demolition_plan|enlarged_plan|diagram|legend|riser_diagram|unit_plan|roof_plan",
  "scale": "Drawing scale or null",
  "sheet_number": "Sheet number or null",
  "elements": [
    {{
      "type": "structural_member|fixture|equipment|annotation|dimension|grid_line|section_cut|detail_callout|room_label|material_indication|symbol|schedule_entry|note|title_block_info|revision|duct|pipe|diffuser|thermostat|valve|damper",
      "text": "Exact text",
      "context": "Relationship and meaning",
      "trade": "Architecture|Electrical|Plumbing|Mechanical|HVAC|Fire Protection|Structural",
      "csi_division": "XX - Division Name"
    }}
  ],
  "missing_text": ["List of ANY text visible in the image that was NOT in the extracted text above. Include the EXACT text."],
  "general_notes": "COMPLETE verbatim transcription of any general notes section on this page. Transcribe every line exactly as it appears.",
  "key_notes": "COMPLETE verbatim transcription of any key notes section. Every numbered item transcribed fully. Do NOT reorder or summarize.",
  "title_block": {{
    "project_name": "", "sheet_title": "", "sheet_number": "",
    "architect": "", "date": "", "revision": "", "scale": ""
  }},
  "trades": ["All trades"],
  "csi_divisions": ["All CSI divisions"]
}}

CRITICAL:
- The "missing_text" field is the most important for quality.
- For general_notes and key_notes: transcribe VERBATIM. Do NOT reorder, rephrase, or summarize.
- If notes are numbered (1. 2. 3.), keep the exact numbering from the drawing."""


class VisionIntelligenceAgent(BaseAgent):
    name = "VisionIntelligenceAgent"
    expertise = "GPT-4.1 Vision analysis, relationship mapping, gap detection"

    def run(self, state: ExtractionState) -> AgentResult:
        if not _client:
            return AgentResult(
                agent_name=self.name, blocks_added=0, chars_added=0,
                status="error", message="OpenAI client not initialized",
            )

        # Build context from previously extracted text
        extracted_text = "\n".join(
            f"[{b.source}] {b.text}" for b in state.blocks
        )

        prompt = _build_analysis_prompt(extracted_text, state.gaps, state.attempt)
        b64_image = _encode_image(state.image_path)

        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Analyze page {state.page_num}. Focus on finding any text the OCR agents missed."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}", "detail": "high"}},
                ],
            },
        ]

        model = VISION_MODEL
        start = time.perf_counter()

        try:
            for attempt_num in range(1, MAX_RETRIES + 1):
                try:
                    response = _client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=VISION_MAX_TOKENS,
                        temperature=VISION_TEMPERATURE,
                        timeout=PAGE_TIMEOUT_SECONDS,
                        response_format={"type": "json_object"},
                    )
                    break
                except AuthenticationError:
                    return AgentResult(
                        agent_name=self.name, blocks_added=0, chars_added=0,
                        status="error", message="Auth failed",
                    )
                except Exception as e:
                    if _is_retryable(e) and attempt_num < MAX_RETRIES:
                        delay = RETRY_BASE_DELAY * (2 ** (attempt_num - 1)) + random.uniform(0, 1)
                        time.sleep(delay)
                    elif model == VISION_MODEL:
                        model = VISION_MODEL_FALLBACK
                    else:
                        raise

            elapsed_ms = int((time.perf_counter() - start) * 1000)
            usage = response.usage
            cost = _compute_cost(model, usage.prompt_tokens, usage.completion_tokens)

            state.total_input_tokens += usage.prompt_tokens
            state.total_output_tokens += usage.completion_tokens
            state.total_cost_usd += cost
            state.model_used = model

            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                lines = raw.split("\n")
                raw = "\n".join(lines[1:-1]).strip()

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                repaired = raw
                repaired += "]" * max(0, repaired.count("[") - repaired.count("]"))
                repaired += "}" * max(0, repaired.count("{") - repaired.count("}"))
                try:
                    data = json.loads(repaired)
                except json.JSONDecodeError:
                    data = {}

            # Store structured analysis
            state.page_summary = data.get("page_summary", state.page_summary)
            state.drawing_type = data.get("drawing_type", state.drawing_type)
            state.scale = data.get("scale", state.scale)
            state.sheet_number = data.get("sheet_number", state.sheet_number)
            state.elements = data.get("elements", state.elements)
            state.title_block = data.get("title_block", state.title_block)
            state.trades = data.get("trades", state.trades)
            state.csi_divisions = data.get("csi_divisions", state.csi_divisions)

            # Capture notes from VLM (always take the longest/most complete version)
            gn = data.get("general_notes", "")
            if gn and len(gn) > len(state.general_notes):
                state.general_notes = gn
            kn = data.get("key_notes", "")
            if kn and len(kn) > len(state.key_notes):
                state.key_notes = kn

            # Add missing text blocks found by VLM
            added = 0
            chars = 0
            for mt in data.get("missing_text", []):
                if self._add_block(
                    state, text=mt, bbox_pt=(0, 0, 0, 0),
                    confidence=0.85, source="vlm_gap_fill",
                    category="vlm_discovered",
                ):
                    added += 1
                    chars += len(mt)

            logger.info(
                f"[{self.name}] Attempt {state.attempt}: "
                f"{added} missing texts found, {len(data.get('elements', []))} elements, "
                f"cost=${cost:.4f}, time={elapsed_ms}ms"
            )

            return AgentResult(
                agent_name=self.name,
                blocks_added=added,
                chars_added=chars,
                status="success",
            )

        except Exception as e:
            logger.error(f"[{self.name}] Failed: {type(e).__name__}")
            return AgentResult(
                agent_name=self.name, blocks_added=0, chars_added=0,
                status="error", message=str(type(e).__name__),
            )
