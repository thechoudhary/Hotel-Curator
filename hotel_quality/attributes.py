from __future__ import annotations

import re
from dataclasses import dataclass


ATTRIBUTES = [
    "cleanliness",
    "wifi_quality",
    "staff_service",
    "noise_level",
    "room_size",
]


ATTRIBUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "cleanliness": (
        "clean",
        "spotless",
        "dirty",
        "filthy",
        "stain",
        "stained",
        "bathroom",
        "housekeeping",
        "sheets",
        "carpet",
        "smell",
        "smelled",
        "fresh",
    ),
    "wifi_quality": (
        "wifi",
        "wi-fi",
        "internet",
        "connection",
        "signal",
        "online",
        "bandwidth",
    ),
    "staff_service": (
        "staff",
        "service",
        "front desk",
        "reception",
        "receptionist",
        "manager",
        "check in",
        "check-in",
        "helpful",
        "ignored",
        "rude",
    ),
    "noise_level": (
        "noise",
        "noisy",
        "quiet",
        "loud",
        "thin walls",
        "hallway",
        "street",
        "sleeping",
        "sound",
    ),
    "room_size": (
        "room size",
        "spacious",
        "large room",
        "small room",
        "tiny",
        "cramped",
        "room was small",
        "rooms were small",
        "space",
    ),
}


@dataclass(frozen=True)
class AttributeMatch:
    attribute: str
    matched_terms: tuple[str, ...]
    confidence: float


def _contains_term(text: str, term: str) -> bool:
    escaped = re.escape(term.lower())
    if " " in term or "-" in term:
        return escaped in text
    return re.search(rf"\b{escaped}\b", text) is not None


def detect_attributes(sentence: str) -> list[AttributeMatch]:
    text = sentence.lower()
    matches: list[AttributeMatch] = []

    for attribute, terms in ATTRIBUTE_KEYWORDS.items():
        matched = tuple(term for term in terms if _contains_term(text, term))
        if matched:
            confidence = min(0.95, 0.58 + 0.12 * len(matched))
            matches.append(AttributeMatch(attribute, matched, confidence))

    return matches

