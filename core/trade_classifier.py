"""
Trade/CSI classification.
Primary: extracted from VLM output (zero extra cost).
"""

import logging
from typing import Dict, List

logger = logging.getLogger("visionocr.trade")


def classify_from_vision(vision_trades: List[str], vision_csi: List[str]) -> Dict:
    """Build trade/CSI dict from VLM output (no extra API call)."""
    trades_dict = {str(i): t for i, t in enumerate(vision_trades)} if vision_trades else {}
    csi_dict = {str(i): c for i, c in enumerate(vision_csi)} if vision_csi else {}
    return {
        "trade": trades_dict.get("0"),
        "trades": trades_dict,
        "csi_division": csi_dict,
        "tradeProcessed": True,
    }


def merge_page_trades(page_results: list) -> Dict:
    """Merge trade classifications from multiple pages into one document."""
    all_trades: List[str] = []
    all_csi: List[str] = []

    for pr in page_results:
        if hasattr(pr, "trades"):
            all_trades.extend(pr.trades)
        if hasattr(pr, "csi_divisions"):
            all_csi.extend(pr.csi_divisions)

    seen_trades: set = set()
    unique_trades = []
    for t in all_trades:
        if t.lower() not in seen_trades:
            seen_trades.add(t.lower())
            unique_trades.append(t)

    seen_csi: set = set()
    unique_csi = []
    for c in all_csi:
        if c.lower() not in seen_csi:
            seen_csi.add(c.lower())
            unique_csi.append(c)

    return classify_from_vision(unique_trades, unique_csi)
