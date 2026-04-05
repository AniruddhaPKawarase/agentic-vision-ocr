"""
Multi-Agent Pipeline Orchestrator with Back-Propagation.

Architecture:
  Agent 1: StructuralTextAgent    — PDF text layer (fitz)
  Agent 2: OCRSpecialistAgent     — Tesseract 3-tier OCR
  Agent 3: VisionIntelligenceAgent — GPT-4.1 Vision analysis
  Agent 4: GapDetectionAgent      — QA validation + coverage calculation
  Agent 5: QualityInspectorAgent  — Targeted gap filling (VLM)

Flow:
  Attempt 1: Agent 1 → 2 → 3 → 4
    If coverage < 100% → back-propagate
  Attempt 2: Agent 5 → 4 (focused on gaps)
    If coverage < 100% → back-propagate
  Attempt 3: Agent 3 (with gap context) → 5 → 4
    If still incomplete → report remaining gaps and ask user

Max 3 attempts. Early exit if 100% achieved.
"""

import logging
import time
from typing import Dict, List, Optional

from core.agents.base import AgentResult, ExtractionState
from core.agents.gap_detection_agent import GapDetectionAgent
from core.agents.ocr_specialist_agent import OCRSpecialistAgent
from core.agents.quality_inspector_agent import QualityInspectorAgent
from core.agents.structural_text_agent import StructuralTextAgent
from core.agents.vision_intelligence_agent import VisionIntelligenceAgent
from core.pdf_processor import PageResult

logger = logging.getLogger("visionocr.pipeline")

MAX_ATTEMPTS = 5
TARGET_COVERAGE = 95.0  # % — above this we consider extraction complete


def run_extraction_pipeline(
    page_result: PageResult,
) -> ExtractionState:
    """Run the multi-agent extraction pipeline with back-propagation.

    Returns the final ExtractionState with all accumulated results.
    """
    state = ExtractionState(
        page_num=page_result.page_number,
        image_path=page_result.image_path,
        tile_paths=page_result.tile_paths,
        page_width_pt=page_result.page_width,
        page_height_pt=page_result.page_height,
    )

    # Instantiate agents
    structural = StructuralTextAgent(fitz_blocks=page_result.blocks)
    ocr = OCRSpecialistAgent(fitz_blocks=page_result.blocks)
    vision = VisionIntelligenceAgent()
    gap_detector = GapDetectionAgent()
    inspector = QualityInspectorAgent()

    all_results: List[Dict] = []
    pipeline_start = time.perf_counter()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        state.attempt = attempt
        attempt_start = time.perf_counter()
        attempt_results = []

        print(f"\n    {'─'*50}")
        print(f"    Pipeline Attempt {attempt}/{MAX_ATTEMPTS}")
        print(f"    {'─'*50}")

        if attempt == 1:
            # Full pipeline: Agent 1 → 2 → 3 → 4
            for agent in [structural, ocr, vision, gap_detector]:
                result = agent.run(state)
                attempt_results.append(result)
                _print_agent_result(agent.name, result, state)

        elif attempt == 2:
            # Focused: Agent 5 (inspector with gaps) → 4
            for agent in [inspector, gap_detector]:
                result = agent.run(state)
                attempt_results.append(result)
                _print_agent_result(agent.name, result, state)

        elif attempt == 3:
            # Re-analyze: Agent 3 (with gap context) → 5 → 4
            for agent in [vision, inspector, gap_detector]:
                result = agent.run(state)
                attempt_results.append(result)
                _print_agent_result(agent.name, result, state)

        elif attempt == 4:
            # Deep inspection: Agent 5 → 4
            for agent in [inspector, gap_detector]:
                result = agent.run(state)
                attempt_results.append(result)
                _print_agent_result(agent.name, result, state)

        else:
            # Final attempt: Full re-analysis → 5 → 4
            for agent in [vision, inspector, gap_detector]:
                result = agent.run(state)
                attempt_results.append(result)
                _print_agent_result(agent.name, result, state)

        attempt_ms = int((time.perf_counter() - attempt_start) * 1000)
        all_results.append({
            "attempt": attempt,
            "elapsed_ms": attempt_ms,
            "results": [
                {"agent": r.agent_name, "status": r.status,
                 "blocks_added": r.blocks_added, "message": r.message}
                for r in attempt_results
            ],
            "coverage": state.extraction_coverage,
            "gaps": list(state.gaps),
            "total_blocks": state.block_count(),
            "total_chars": state.total_chars(),
        })

        print(f"\n    Attempt {attempt} complete: "
              f"coverage={state.extraction_coverage}%, "
              f"blocks={state.block_count()}, "
              f"chars={state.total_chars()}, "
              f"gaps={len(state.gaps)}, "
              f"time={attempt_ms}ms")

        # Check if we've achieved target coverage
        if state.extraction_coverage >= TARGET_COVERAGE:
            print(f"    ✅ Target coverage achieved ({state.extraction_coverage}% >= {TARGET_COVERAGE}%)")
            break

        if attempt < MAX_ATTEMPTS:
            print(f"    ⚠️ Coverage below target — back-propagating to attempt {attempt + 1}")
        else:
            print(f"    ⚠️ Max attempts reached. Coverage: {state.extraction_coverage}%")
            if state.gaps:
                print(f"    Remaining gaps:")
                for g in state.gaps:
                    print(f"      - {g}")

    total_ms = int((time.perf_counter() - pipeline_start) * 1000)
    logger.info(
        f"Pipeline complete: {state.attempt} attempts, "
        f"coverage={state.extraction_coverage}%, "
        f"blocks={state.block_count()}, "
        f"chars={state.total_chars()}, "
        f"cost=${state.total_cost_usd:.4f}, "
        f"time={total_ms}ms"
    )

    return state


def _print_agent_result(name: str, result: AgentResult, state: ExtractionState):
    """Print a concise agent result line."""
    status_icon = {
        "success": "✅", "partial": "⚠️",
        "skipped": "⏭️", "error": "❌",
    }.get(result.status, "?")

    print(
        f"    {status_icon} {name}: "
        f"+{result.blocks_added} blocks, "
        f"+{result.chars_added} chars "
        f"| Total: {state.block_count()} blocks, {state.total_chars()} chars"
        f"{f' | {result.message}' if result.message else ''}"
    )
