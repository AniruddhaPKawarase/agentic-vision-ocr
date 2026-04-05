"""
Base agent class for the multi-agent extraction pipeline.

Each agent is a 30+ year domain expert that processes a PDF page
and contributes its specialized extraction to the shared ExtractionState.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("visionocr.agents")


@dataclass
class ExtractionBlock:
    """A single extracted text block with provenance."""
    text: str
    bbox_pt: tuple  # (x0, y0, x1, y1) in PDF points
    bbox_px: tuple   # (x, y, w, h) in pixels
    confidence: float
    source: str  # which agent extracted this
    agent_name: str
    attempt: int  # which pipeline attempt
    category: str = ""
    lines_merged: int = 1


@dataclass
class ExtractionState:
    """Shared state passed through the agent pipeline. Accumulates results."""
    page_num: int
    image_path: str
    tile_paths: List[str]
    page_width_pt: float
    page_height_pt: float

    # Accumulated extraction data
    blocks: List[ExtractionBlock] = field(default_factory=list)
    vision_analysis: Optional[Dict] = None
    general_notes: str = ""
    key_notes: str = ""
    title_block: Dict = field(default_factory=dict)
    trades: List[str] = field(default_factory=list)
    csi_divisions: List[str] = field(default_factory=list)
    page_summary: str = ""
    drawing_type: str = "unknown"
    scale: Optional[str] = None
    sheet_number: Optional[str] = None
    elements: List[Dict] = field(default_factory=list)

    # Quality metrics
    extraction_coverage: float = 0.0  # 0-100%
    gaps: List[str] = field(default_factory=list)
    attempt: int = 1

    # Cost tracking
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    model_used: str = ""

    def unique_text_set(self) -> set:
        """All unique extracted texts (lowered) for dedup."""
        return {b.text.lower().strip() for b in self.blocks if b.text.strip()}

    def block_count(self) -> int:
        return len(self.blocks)

    def total_chars(self) -> int:
        return sum(len(b.text) for b in self.blocks)


@dataclass(frozen=True)
class AgentResult:
    """Result from a single agent's run."""
    agent_name: str
    blocks_added: int
    chars_added: int
    status: str  # "success", "partial", "skipped", "error"
    message: str = ""


class BaseAgent(ABC):
    """Abstract base for all extraction agents."""

    name: str = "BaseAgent"
    expertise: str = "General"

    @abstractmethod
    def run(self, state: ExtractionState) -> AgentResult:
        """Execute this agent's extraction on the shared state.

        Must modify state.blocks in-place (append new blocks).
        Must NOT remove or modify existing blocks from other agents.
        """
        ...

    def _dedup_text(self, new_text: str, state: ExtractionState) -> bool:
        """Returns True if this text is already extracted."""
        existing = state.unique_text_set()
        return new_text.lower().strip() in existing

    def _add_block(
        self,
        state: ExtractionState,
        text: str,
        bbox_pt: tuple,
        confidence: float,
        source: str,
        category: str = "",
        bbox_px: tuple = (0, 0, 0, 0),
        lines_merged: int = 1,
    ) -> bool:
        """Add a block to state if not duplicate. Returns True if added."""
        if not text or len(text.strip()) < 2:
            return False
        if self._dedup_text(text, state):
            return False
        state.blocks.append(ExtractionBlock(
            text=text.strip(),
            bbox_pt=bbox_pt,
            bbox_px=bbox_px,
            confidence=confidence,
            source=source,
            agent_name=self.name,
            attempt=state.attempt,
            category=category,
            lines_merged=lines_merged,
        ))
        return True
