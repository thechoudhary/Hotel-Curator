from __future__ import annotations

import re


SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def clean_text(text: object) -> str:
    if text is None:
        return ""
    cleaned = str(text)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def split_sentences(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []

    parts = [part.strip(" \t\r\n\"'") for part in SENTENCE_BOUNDARY_RE.split(text)]
    return [part for part in parts if part]

