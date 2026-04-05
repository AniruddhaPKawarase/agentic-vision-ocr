"""
Agent 2: OCR Specialist Agent
30+ year expertise in optical character recognition for construction drawings.

Runs three-tier Tesseract OCR:
  Tier 2: Crop-OCR garbled blocks detected by Agent 1
  Tier 3: Full-page OCR with auto-zone detection and line merge

Catches text rendered as vector graphics (SHX fonts, CAD-generated paths)
that are invisible to Agent 1's PDF text layer extraction.
"""

import logging
from typing import List

from core.agents.base import AgentResult, BaseAgent, ExtractionState
from core.ocr_engine import (
    is_available,
    run_three_tier_ocr,
)
from core.pdf_processor import TextBlock

logger = logging.getLogger("visionocr.agents.ocr")


class OCRSpecialistAgent(BaseAgent):
    name = "OCRSpecialistAgent"
    expertise = "Tesseract OCR, garbled font detection, zone-based line merge"

    def __init__(self, fitz_blocks: List[TextBlock] = None):
        self._fitz_blocks = fitz_blocks or []

    def run(self, state: ExtractionState) -> AgentResult:
        if not is_available():
            logger.warning(f"[{self.name}] Tesseract not available — skipping")
            return AgentResult(
                agent_name=self.name, blocks_added=0, chars_added=0,
                status="skipped", message="Tesseract not installed",
            )

        ocr_blocks = run_three_tier_ocr(
            image_path=state.image_path,
            tile_paths=state.tile_paths,
            fitz_blocks=self._fitz_blocks,
            page_width_pt=state.page_width_pt,
            page_height_pt=state.page_height_pt,
            page_num=state.page_num,
        )

        added = 0
        chars = 0

        for ob in ocr_blocks:
            if self._add_block(
                state,
                text=ob.text,
                bbox_pt=ob.bbox_pt,
                confidence=ob.confidence,
                source=ob.source,
                category="ocr_extracted",
                bbox_px=ob.bbox_px,
                lines_merged=ob.lines_merged,
            ):
                added += 1
                chars += len(ob.text)

        logger.info(
            f"[{self.name}] Attempt {state.attempt}: "
            f"{added} new blocks from {len(ocr_blocks)} OCR results"
        )

        return AgentResult(
            agent_name=self.name,
            blocks_added=added,
            chars_added=chars,
            status="success",
        )
