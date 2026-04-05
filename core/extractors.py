"""
Utility extractors: contacts, measurements, notes.
Operates on PyMuPDF text blocks.
"""

import re
from dataclasses import dataclass
from typing import List, Dict

from core.pdf_processor import TextBlock


@dataclass(frozen=True)
class NoteBlock:
    text: str
    bbox: tuple
    page: int


def extract_contacts(full_text: str) -> Dict:
    """Extract emails, phones, websites, addresses from page text."""
    emails = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", full_text)
    phones = re.findall(
        r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}",
        full_text,
    )
    websites = re.findall(
        r"(?:https?://)?(?:www\.)[a-zA-Z0-9\.-]+\.[a-z]{2,}", full_text
    )
    addresses = re.findall(
        r"\d{1,5}\s[\w\s\.,#-]+(?:Street|St|Ave|Avenue|Road|Rd|"
        r"Boulevard|Blvd|Suite|Ste|Floor|NY|NJ|CA|TX|USA)",
        full_text,
        re.I,
    )
    return {
        "emails": sorted(set(emails)),
        "phone_numbers": sorted(set(phones)),
        "websites": sorted(set(websites)),
        "addresses": sorted(set(addresses)),
    }


def extract_measurements(full_text: str) -> List[str]:
    """Extract dimensions and measurement values."""
    patterns = [
        r"\d+'\s*-?\s*\d+\"",          # 8'-0", 12' - 6"
        r"\d+(?:\.\d+)?\s*(?:mm|cm|m|ft|in)\b",  # 100mm, 2.5m
        r"R\s*=\s*\d+\.?\d*\s*(?:m|mm|ft|in)?",   # R=5.0ft
        r"Scale\s*[:=]\s*[\d/\"'\-\s]+",           # Scale: 1/4" = 1'-0"
        r"\d+/\d+\"\s*=\s*\d+'-\d+\"",             # 3/16" = 1'-0"
        r"\d+:\d+\s*(?:pitch|slope)?",              # 12:12 pitch
    ]
    matches = []
    for p in patterns:
        found = re.findall(p, full_text, re.I)
        matches.extend(found)
    return sorted(set(matches))


_NOTE_KEYWORDS = re.compile(
    r"(?:GENERAL\s+)?NOTES?\s*:|DEMOLITION\s+NOTES|KEY\s+NOTES|"
    r"LEGEND|ABBREVIATIONS|SYMBOLS",
    re.I,
)


def extract_notes(blocks: List[TextBlock]) -> List[NoteBlock]:
    """Identify note section headers from text blocks."""
    notes = []
    for block in blocks:
        if _NOTE_KEYWORDS.search(block.text):
            notes.append(NoteBlock(
                text=block.text,
                bbox=block.bbox,
                page=block.page,
            ))
    return notes
