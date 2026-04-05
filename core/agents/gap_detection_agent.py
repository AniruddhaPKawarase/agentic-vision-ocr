"""
Agent 4: Gap Detection Agent
30+ year expertise in construction document quality assurance.

Cross-validates extraction results against expected content:
1. Checks if title block fields are populated
2. Checks if notes sections are complete (numbered items sequential)
3. Checks text density vs page complexity
4. Identifies areas of the drawing with no extracted text
5. Calculates extraction coverage percentage

This agent DOES NOT extract text — it identifies GAPS for back-propagation.
"""

import logging
import re
from typing import List, Tuple

from core.agents.base import AgentResult, BaseAgent, ExtractionState

logger = logging.getLogger("visionocr.agents.gap")


def _check_title_block(state: ExtractionState) -> List[str]:
    """Check if title block has essential fields."""
    gaps = []
    tb = state.title_block or {}
    required = ["project_name", "sheet_title", "sheet_number"]
    for field in required:
        if not tb.get(field):
            gaps.append(f"Title block missing: {field}")
    return gaps


def _check_notes_completeness(state: ExtractionState) -> List[str]:
    """Check if numbered note sequences are complete (no gaps in numbering)."""
    gaps = []
    all_text = " ".join(b.text for b in state.blocks)
    all_text += " " + state.general_notes + " " + state.key_notes

    # Find all numbered items like "1.", "2.", "15."
    numbers = re.findall(r"\b(\d+)\.\s", all_text)
    if numbers:
        nums = sorted(set(int(n) for n in numbers))
        if nums:
            max_num = nums[-1]
            expected = set(range(1, max_num + 1))
            missing = expected - set(nums)
            if missing and len(missing) <= 10:
                gaps.append(
                    f"Numbered notes sequence has gaps: missing items "
                    f"{sorted(missing)} (found 1-{max_num})"
                )
    return gaps


def _check_text_density(state: ExtractionState) -> Tuple[float, List[str]]:
    """Estimate extraction coverage based on text density metrics."""
    gaps = []
    total_chars = state.total_chars()
    block_count = state.block_count()

    # For a typical construction drawing page:
    # - Cover sheet: 2000-5000 chars
    # - Floor plan: 1000-8000 chars
    # - Details: 2000-10000 chars
    # - Schedules: 5000-20000 chars
    min_expected = 500
    good_threshold = 2000

    if total_chars < min_expected:
        coverage = max(20.0, total_chars / min_expected * 60)
        gaps.append(
            f"Low text extraction: {total_chars} chars / {block_count} blocks "
            f"(expected > {min_expected} chars for this drawing type)"
        )
    elif total_chars < good_threshold:
        coverage = 60 + (total_chars - min_expected) / (good_threshold - min_expected) * 30
    else:
        coverage = min(100.0, 90 + (total_chars - good_threshold) / 10000 * 10)

    # Check if OCR agent contributed
    ocr_blocks = [b for b in state.blocks if "ocr" in b.source.lower() or "vlm" in b.source.lower()]
    fitz_blocks = [b for b in state.blocks if b.source == "fitz_native"]

    if not ocr_blocks and total_chars < good_threshold:
        gaps.append("No OCR blocks found — vector-rendered text may be missed")
        coverage = min(coverage, 60.0)

    # Check notes
    has_notes = bool(state.general_notes) or bool(state.key_notes)
    notes_blocks = [b for b in state.blocks if b.category in ("note", "note_header")]
    if notes_blocks and not has_notes:
        gaps.append("Note headers found but no note content extracted")
        coverage = min(coverage, 80.0)

    return round(coverage, 1), gaps


def _check_drawing_type_specific(state: ExtractionState) -> List[str]:
    """Check for drawing-type-specific expected content."""
    gaps = []
    dt = state.drawing_type.lower()

    if "plan" in dt or "floor" in dt:
        # Floor plans should have room labels, grid lines, dimensions
        has_dimensions = any(
            b.category == "dimension" or re.search(r"\d+['\"-]", b.text)
            for b in state.blocks
        )
        if not has_dimensions:
            gaps.append("Floor plan but no dimensions extracted")

    if "schedule" in dt:
        # Schedules should have lots of text (tables)
        if state.total_chars() < 3000:
            gaps.append("Schedule drawing but low text count — table content may be missed")

    if "detail" in dt:
        # Details should have material callouts and dimensions
        if state.block_count() < 20:
            gaps.append("Detail drawing but fewer than 20 text blocks — annotations may be missed")

    return gaps


class GapDetectionAgent(BaseAgent):
    name = "GapDetectionAgent"
    expertise = "Construction document QA, extraction completeness verification"

    def run(self, state: ExtractionState) -> AgentResult:
        all_gaps = []

        # Run all checks
        all_gaps.extend(_check_title_block(state))
        all_gaps.extend(_check_notes_completeness(state))

        coverage, density_gaps = _check_text_density(state)
        all_gaps.extend(density_gaps)

        all_gaps.extend(_check_drawing_type_specific(state))

        # Update state
        state.extraction_coverage = coverage
        state.gaps = all_gaps

        status = "success" if coverage >= 95 else "partial"

        logger.info(
            f"[{self.name}] Attempt {state.attempt}: "
            f"coverage={coverage}%, gaps={len(all_gaps)}, "
            f"blocks={state.block_count()}, chars={state.total_chars()}"
        )

        if all_gaps:
            for g in all_gaps:
                logger.info(f"  GAP: {g}")

        return AgentResult(
            agent_name=self.name,
            blocks_added=0,
            chars_added=0,
            status=status,
            message=f"Coverage: {coverage}%, {len(all_gaps)} gaps found",
        )
