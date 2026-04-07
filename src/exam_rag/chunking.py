from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .config import ChunkingConfig
from .utils import normalize_whitespace


@dataclass(slots=True)
class ParsedSection:
    source_path: str
    location: str
    text: str
    metadata: dict[str, Any] | None = None


def _section(
    section: ParsedSection,
    *,
    location: str | None = None,
    text: str | None = None,
    metadata_updates: dict[str, Any] | None = None,
) -> ParsedSection:
    metadata = dict(section.metadata or {})
    if metadata_updates:
        metadata.update(metadata_updates)
    return ParsedSection(
        source_path=section.source_path,
        location=location or section.location,
        text=text if text is not None else section.text,
        metadata=metadata,
    )


SENTENCE_RE = re.compile(r"(?<=[\.\!\?])\s+")


def _word_window_chunk(section: ParsedSection, max_chunk_words: int, overlap_words: int) -> list[ParsedSection]:
    cleaned = normalize_whitespace(section.text)
    if not cleaned:
        return []
    words = cleaned.split()
    if len(words) <= max_chunk_words:
        return [section]

    chunks: list[ParsedSection] = []
    start = 0
    index = 1
    step = max(1, max_chunk_words - overlap_words)
    while start < len(words):
        slice_words = words[start : start + max_chunk_words]
        chunk_text = " ".join(slice_words)
        location = f"{section.location}#chunk-{index}"
        chunks.append(_section(section, location=location, text=chunk_text))
        if start + max_chunk_words >= len(words):
            break
        start += step
        index += 1
    if len(chunks) > 1 and len(chunks[-1].text.split()) < max(1, overlap_words):
        merged_text = f"{chunks[-2].text} {chunks[-1].text}"
        chunks[-2] = _section(chunks[-2], text=normalize_whitespace(merged_text))
        chunks.pop()
    return chunks


def _split_sentences(text: str) -> list[str]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    sentences = [normalize_whitespace(part) for part in SENTENCE_RE.split(cleaned)]
    return [sentence for sentence in sentences if sentence]


def _sentence_window_chunk(section: ParsedSection, config: ChunkingConfig) -> list[ParsedSection]:
    cleaned = normalize_whitespace(section.text)
    if not cleaned:
        return []
    sentences = _split_sentences(cleaned)
    if not sentences:
        return []
    if len(cleaned.split()) <= config.max_chunk_words:
        return [_section(section, text=cleaned)]

    chunks: list[ParsedSection] = []
    index = 1
    start = 0
    while start < len(sentences):
        current: list[str] = []
        total_words = 0
        cursor = start
        while cursor < len(sentences):
            sentence = sentences[cursor]
            sentence_words = len(sentence.split())
            if current and total_words + sentence_words > config.max_chunk_words:
                break
            if sentence_words > config.max_chunk_words:
                oversized = _section(section, location=f"{section.location}#sentence-oversized-{index}", text=sentence)
                chunks.extend(_word_window_chunk(oversized, config.max_chunk_words, config.overlap_words))
                cursor += 1
                break
            current.append(sentence)
            total_words += sentence_words
            cursor += 1
        if current:
            chunks.append(_section(section, location=f"{section.location}#sentence-{index}", text=" ".join(current)))
        if cursor >= len(sentences):
            break
        start = max(start + 1, cursor - max(0, config.sentence_overlap))
        index += 1
    if len(chunks) > 1 and len(chunks[-1].text.split()) < config.min_chunk_words:
        chunks[-2] = _section(chunks[-2], text=normalize_whitespace(f"{chunks[-2].text} {chunks[-1].text}"))
        chunks.pop()
    return chunks or [_section(section, text=cleaned)]


def _paragraph_preserving_chunk(section: ParsedSection, config: ChunkingConfig) -> list[ParsedSection]:
    cleaned = normalize_whitespace(section.text)
    if not cleaned:
        return []
    if len(cleaned.split()) <= config.max_chunk_words:
        return [_section(section, text=cleaned)]
    return _word_window_chunk(section, config.max_chunk_words, config.overlap_words)


def _is_heading_like(text: str) -> bool:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return False
    if cleaned.startswith("#"):
        return True
    words = cleaned.split()
    if len(words) > 12:
        return False
    if cleaned.endswith((".", "?", "!")):
        return False
    if cleaned.endswith(":"):
        return True
    title_like = sum(1 for word in words if word[:1].isupper()) >= max(1, len(words) - 1)
    return title_like


def _coalesce_heading_with_following(sections: list[ParsedSection]) -> list[ParsedSection]:
    merged: list[ParsedSection] = []
    index = 0
    while index < len(sections):
        current = sections[index]
        cleaned = normalize_whitespace(current.text)
        if (
            cleaned
            and _is_heading_like(cleaned)
            and index + 1 < len(sections)
        ):
            following = sections[index + 1]
            following_cleaned = normalize_whitespace(following.text)
            if (
                following.source_path == current.source_path
                and following_cleaned
                and not _is_heading_like(following_cleaned)
            ):
                merged.append(
                    _section(
                        current,
                        text=f"{cleaned}\n\n{following_cleaned}",
                        metadata_updates={
                            "section_type": "heading_with_body",
                            "following_location": following.location,
                        },
                    )
                )
                index += 2
                continue
        merged.append(_section(current, text=cleaned or current.text))
        index += 1
    return merged


def _heading_or_page_aware_chunk(sections: list[ParsedSection], config: ChunkingConfig) -> list[ParsedSection]:
    chunked: list[ParsedSection] = []
    buffer_sections: list[ParsedSection] = []
    buffer_words = 0
    chunk_index = 1

    def flush() -> None:
        nonlocal buffer_sections, buffer_words, chunk_index
        if not buffer_sections:
            return
        text = " ".join(normalize_whitespace(section.text) for section in buffer_sections if normalize_whitespace(section.text))
        if not text:
            buffer_sections = []
            buffer_words = 0
            return
        location = f"{buffer_sections[0].location}#group-{chunk_index}"
        merged = _section(
            buffer_sections[0],
            location=location,
            text=text,
            metadata_updates={"section_type": "grouped_section"},
        )
        if len(text.split()) <= config.max_chunk_words:
            chunked.append(merged)
        else:
            chunked.extend(_word_window_chunk(merged, config.max_chunk_words, config.overlap_words))
        buffer_sections = []
        buffer_words = 0
        chunk_index += 1

    for section in sections:
        cleaned = normalize_whitespace(section.text)
        if not cleaned:
            continue
        words = len(cleaned.split())
        section_is_page = section.location.startswith("page:")
        heading_like = _is_heading_like(cleaned)
        if buffer_sections and buffer_sections[-1].source_path != section.source_path:
            flush()
        if section_is_page or heading_like:
            flush()
            if heading_like and words <= config.max_chunk_words:
                chunked.append(_section(section, text=cleaned))
            else:
                chunked.extend(_paragraph_preserving_chunk(section, config))
            continue
        if buffer_sections and buffer_words + words > config.max_chunk_words:
            flush()
        buffer_sections.append(_section(section, text=cleaned))
        buffer_words += words
    flush()
    return chunked


def _hierarchical_chunk(section: ParsedSection, config: ChunkingConfig) -> list[ParsedSection]:
    cleaned = normalize_whitespace(section.text)
    if not cleaned:
        return []
    if len(cleaned.split()) <= config.max_chunk_words:
        return [_section(section, text=cleaned)]
    sentence_chunks = _sentence_window_chunk(section, config)
    final_chunks: list[ParsedSection] = []
    for chunk in sentence_chunks:
        if len(normalize_whitespace(chunk.text).split()) <= config.max_chunk_words:
            final_chunks.append(chunk)
        else:
            final_chunks.extend(_word_window_chunk(chunk, config.max_chunk_words, config.overlap_words))
    return final_chunks


def chunk_sections(sections: list[ParsedSection], config: ChunkingConfig) -> list[ParsedSection]:
    strategy = config.strategy
    normalized_sections = _coalesce_heading_with_following(sections)
    if strategy == "heading_or_page_aware":
        return _heading_or_page_aware_chunk(normalized_sections, config)

    chunked: list[ParsedSection] = []
    for section in normalized_sections:
        if strategy == "word_window":
            chunked.extend(_word_window_chunk(section, config.max_chunk_words, config.overlap_words))
        elif strategy == "sentence_window":
            chunked.extend(_sentence_window_chunk(section, config))
        elif strategy == "paragraph_preserving":
            chunked.extend(_paragraph_preserving_chunk(section, config))
        elif strategy == "hierarchical":
            chunked.extend(_hierarchical_chunk(section, config))
        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")
    return chunked


def chunk_section(section: ParsedSection, chunk_size_words: int, overlap_words: int) -> list[ParsedSection]:
    config = ChunkingConfig(strategy="word_window", max_chunk_words=chunk_size_words, overlap_words=overlap_words)
    return _word_window_chunk(section, config.max_chunk_words, config.overlap_words)
