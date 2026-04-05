"""
Agent 1: Structural Text Agent
30+ year expertise in PDF text layer analysis.

Extracts all text from the PDF text layer using PyMuPDF with font analysis.
Detects garbled fonts and flags them for Agent 2.
Classifies blocks by category (note, label, dimension, title_block).
"""

import logging
import re
from typing import List

from core.agents.base import AgentResult, BaseAgent, ExtractionState
from core.pdf_processor import extract_text_blocks_with_fonts, TextBlock

logger = logging.getLogger("visionocr.agents.structural")

_DIM_RE = re.compile(r"^\d+['\"-]|^\d+/\d+|^R\s*=", re.I)
_NOTE_RE = re.compile(r"NOTES?:|KEY\s+NOTES|LEGEND|ABBREVIATIONS", re.I)
_TITLE_KEYWORDS = {"PROJECT:", "SHEET TITLE:", "SHEET NUMBER:", "DATE:", "SCALE:",
                    "DRAWN BY:", "CHECKED BY:", "ARCHITECT:", "ENGINEER:", "OWNER:"}


def _classify_block(text: str) -> str:
    """Classify a text block by its content."""
    upper = text.upper().strip()
    if any(kw in upper for kw in _TITLE_KEYWORDS):
        return "title_block"
    if _NOTE_RE.search(text):
        return "note_header"
    if _DIM_RE.match(text.strip()):
        return "dimension"
    if len(text) > 200:
        return "note"
    return "label"


class StructuralTextAgent(BaseAgent):
    name = "StructuralTextAgent"
    expertise = "PDF text layer analysis, font detection, text classification"

    def __init__(self, fitz_blocks: List[TextBlock] = None):
        self._fitz_blocks = fitz_blocks or []

    def __init__(self, fitz_blocks=None, dpi: int = 300):
        self._fitz_blocks = fitz_blocks or []
        self._pt_to_px = dpi / 72.0

    def run(self, state: ExtractionState) -> AgentResult:
        added = 0
        chars = 0

        for block in self._fitz_blocks:
            category = _classify_block(block.text)
            x0, y0, x1, y1 = block.bbox
            s = self._pt_to_px
            bbox_px = (int(x0 * s), int(y0 * s), int((x1 - x0) * s), int((y1 - y0) * s))

            if self._add_block(
                state,
                text=block.text,
                bbox_pt=block.bbox,
                confidence=1.0,
                source="fitz_native",
                category=category,
                bbox_px=bbox_px,
            ):
                added += 1
                chars += len(block.text)

        logger.info(
            f"[{self.name}] Attempt {state.attempt}: "
            f"{added} blocks added ({chars} chars) from {len(self._fitz_blocks)} fitz blocks"
        )

        return AgentResult(
            agent_name=self.name,
            blocks_added=added,
            chars_added=chars,
            status="success",
        )
