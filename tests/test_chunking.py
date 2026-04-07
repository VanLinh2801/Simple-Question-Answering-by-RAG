from __future__ import annotations

from exam_rag.chunking import ParsedSection, chunk_sections
from exam_rag.config import ChunkingConfig


def test_word_window_regression_behavior():
    section = ParsedSection(source_path="a.txt", location="paragraph:1", text=" ".join(f"word{i}" for i in range(30)))
    chunks = chunk_sections([section], ChunkingConfig(strategy="word_window", max_chunk_words=10, overlap_words=2))
    assert len(chunks) >= 3
    assert chunks[0].location.endswith("#chunk-1")
    assert len(chunks[0].text.split()) <= 10


def test_sentence_window_preserves_sentence_boundaries():
    text = "Alpha is first. Beta is second. Gamma is third. Delta is fourth."
    section = ParsedSection(source_path="a.txt", location="paragraph:1", text=text)
    chunks = chunk_sections([section], ChunkingConfig(strategy="sentence_window", max_chunk_words=6, sentence_overlap=1, min_chunk_words=2))
    assert len(chunks) >= 2
    assert all(chunk.text.endswith(".") for chunk in chunks)
    assert any("Beta is second." in chunk.text for chunk in chunks)


def test_paragraph_preserving_keeps_short_paragraph_intact():
    section = ParsedSection(source_path="a.txt", location="paragraph:1", text="Short paragraph should stay intact.")
    chunks = chunk_sections([section], ChunkingConfig(strategy="paragraph_preserving", max_chunk_words=20))
    assert len(chunks) == 1
    assert chunks[0].text == "Short paragraph should stay intact."


def test_heading_or_page_aware_does_not_merge_different_files():
    sections = [
        ParsedSection(source_path="a.txt", location="paragraph:1", text="Overview:"),
        ParsedSection(source_path="a.txt", location="paragraph:2", text="Alpha details for the first document."),
        ParsedSection(source_path="b.txt", location="paragraph:1", text="Beta details for the second document."),
    ]
    chunks = chunk_sections(sections, ChunkingConfig(strategy="heading_or_page_aware", max_chunk_words=20))
    assert all(("Alpha details" in chunk.text) ^ ("Beta details" in chunk.text) or "Overview:" in chunk.text for chunk in chunks)


def test_hierarchical_falls_back_from_sentence_to_word_windows():
    long_sentence = " ".join(f"token{i}" for i in range(25)) + "."
    section = ParsedSection(source_path="a.txt", location="paragraph:1", text=long_sentence)
    chunks = chunk_sections([section], ChunkingConfig(strategy="hierarchical", max_chunk_words=10, overlap_words=2))
    assert len(chunks) >= 2
    assert all(len(chunk.text.split()) <= 20 for chunk in chunks)


def test_chunking_merges_heading_with_following_paragraph():
    sections = [
        ParsedSection(source_path="a.txt", location="paragraph:1", text="## What is Machine Learning?"),
        ParsedSection(
            source_path="a.txt",
            location="paragraph:2",
            text="Machine learning is a subset of AI that learns from data.",
        ),
    ]
    chunks = chunk_sections(sections, ChunkingConfig(strategy="hierarchical", max_chunk_words=80))
    assert len(chunks) == 1
    assert "What is Machine Learning?" in chunks[0].text
    assert "subset of AI" in chunks[0].text
