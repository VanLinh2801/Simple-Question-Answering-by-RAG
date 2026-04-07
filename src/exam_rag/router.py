from __future__ import annotations

import re

from .utils import detect_language, normalize_whitespace


MCQ_LINE_RE = re.compile(r"^\s*([A-D]|[1-4])[\)\.\:]?\s+.+$", flags=re.MULTILINE)
INLINE_OPTION_RE = re.compile(r"([A-D])[\)\.\:]\s+([^A-D]+?)(?=(?:\s+[A-D][\)\.\:]\s)|$)")


def extract_inline_options(text: str) -> list[str]:
    matches = INLINE_OPTION_RE.findall(text)
    return [normalize_whitespace(option) for _, option in matches]


def extract_block_options(text: str) -> list[str]:
    options: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        match = re.match(r"^([A-D]|[1-4])[\)\.\:]?\s+(.+)$", line)
        if match:
            options.append(normalize_whitespace(match.group(2)))
    return options


def extract_options(text: str) -> list[str] | None:
    block_options = extract_block_options(text)
    if len(block_options) >= 2:
        return block_options
    inline_options = extract_inline_options(text)
    if len(inline_options) >= 2:
        return inline_options
    return None


def detect_question_type(text: str, options: list[str] | None = None) -> str:
    normalized = normalize_whitespace(text)
    words = normalized.split()
    if options and len(options) >= 2:
        return "multiple_choice"
    if any(marker in normalized.lower() for marker in ["explain", "describe", "analyze", "compare", "discuss", "trình bày", "phân tích"]):
        return "long_answer"
    if len(words) <= 18:
        return "short_answer"
    if len(words) <= 35:
        return "short_answer"
    return "long_answer"


def route_question(text: str, language_override: str | None = None) -> tuple[str, str, list[str] | None]:
    options = extract_options(text)
    detected_language = language_override or detect_language(text)
    detected_type = detect_question_type(text, options)
    return detected_language, detected_type, options
