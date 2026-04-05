"""
Agent 5: Quality Inspector Agent
30+ year expertise in construction document final review.

Final verification pass that uses VLM to visually compare the
extracted data against the actual drawing image.

Only runs when gaps are detected (attempt > 1).
Focuses specifically on the gaps identified by Agent 4.
Uses targeted VLM prompts to extract only the missing content.
"""

import base64
import json
import logging
import time

from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    PAGE_TIMEOUT_SECONDS,
    VISION_MODEL,
    VISION_MODEL_FALLBACK,
    VISION_TEMPERATURE,
)
from core.agents.base import AgentResult, BaseAgent, ExtractionState

logger = logging.getLogger("visionocr.agents.inspector")

_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

_PRICING = {
    "gpt-4.1":      {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
}


class QualityInspectorAgent(BaseAgent):
    name = "QualityInspectorAgent"
    expertise = "Visual verification, targeted gap extraction, final QA"

    def run(self, state: ExtractionState) -> AgentResult:
        # Only run on attempt 2+ when gaps exist
        if state.attempt < 2 or not state.gaps:
            return AgentResult(
                agent_name=self.name, blocks_added=0, chars_added=0,
                status="skipped", message="No gaps to inspect",
            )

        if not _client:
            return AgentResult(
                agent_name=self.name, blocks_added=0, chars_added=0,
                status="error", message="OpenAI client not initialized",
            )

        # Build targeted extraction prompt
        gaps_text = "\n".join(f"- {g}" for g in state.gaps)
        existing_text = "\n".join(b.text for b in state.blocks)[:5000]

        prompt = f"""You are a senior construction QA inspector performing a final review.

EXTRACTION GAPS TO RESOLVE:
{gaps_text}

ALREADY EXTRACTED TEXT (do NOT repeat these):
{existing_text}

Look at the drawing image and extract ONLY the text/information that fills the gaps above.
For numbered notes: if the gap says "missing items 21-35", transcribe items 21 through 35.
For title block gaps: read the exact field values from the title block area.
For missed annotations: look carefully at ALL text on the drawing.

Return JSON:
{{
  "filled_gaps": [
    {{
      "gap": "Description of which gap this fills",
      "text": "The extracted text that fills this gap",
      "confidence": 0.0 to 1.0
    }}
  ],
  "title_block_updates": {{
    "project_name": "if was missing",
    "sheet_title": "if was missing",
    "sheet_number": "if was missing"
  }},
  "remaining_issues": ["Any gaps that could NOT be resolved from the image"]
}}"""

        # Use tiles if available for better resolution
        image_to_use = state.tile_paths[0] if state.tile_paths else state.image_path
        with open(image_to_use, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        start = time.perf_counter()
        model = VISION_MODEL_FALLBACK  # Use mini for targeted extraction (cheaper)

        try:
            response = _client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Fill the extraction gaps from this drawing."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                        ],
                    },
                ],
                max_tokens=8192,
                temperature=VISION_TEMPERATURE,
                timeout=PAGE_TIMEOUT_SECONDS,
                response_format={"type": "json_object"},
            )

            elapsed_ms = int((time.perf_counter() - start) * 1000)
            usage = response.usage
            p = _PRICING.get(model, _PRICING["gpt-4.1"])
            cost = (usage.prompt_tokens * p["input"] + usage.completion_tokens * p["output"]) / 1_000_000

            state.total_input_tokens += usage.prompt_tokens
            state.total_output_tokens += usage.completion_tokens
            state.total_cost_usd += cost

            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:-1]).strip()

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = {"filled_gaps": [], "remaining_issues": state.gaps}

            # Apply filled gaps
            added = 0
            chars = 0
            for fg in data.get("filled_gaps", []):
                text = fg.get("text", "")
                conf = fg.get("confidence", 0.7)
                if self._add_block(
                    state, text=text, bbox_pt=(0, 0, 0, 0),
                    confidence=conf, source="inspector_gap_fill",
                    category="inspector_discovered",
                ):
                    added += 1
                    chars += len(text)

            # Apply title block updates
            tb_updates = data.get("title_block_updates", {})
            for field, value in tb_updates.items():
                if value and not state.title_block.get(field):
                    state.title_block[field] = value

            # Update remaining gaps
            remaining = data.get("remaining_issues", [])
            state.gaps = remaining

            logger.info(
                f"[{self.name}] Attempt {state.attempt}: "
                f"{added} gap fills, {len(remaining)} remaining issues, "
                f"cost=${cost:.4f}, time={elapsed_ms}ms"
            )

            return AgentResult(
                agent_name=self.name,
                blocks_added=added,
                chars_added=chars,
                status="success" if not remaining else "partial",
                message=f"{len(remaining)} gaps remaining",
            )

        except Exception as e:
            logger.error(f"[{self.name}] Failed: {type(e).__name__}")
            return AgentResult(
                agent_name=self.name, blocks_added=0, chars_added=0,
                status="error", message=str(type(e).__name__),
            )
