from __future__ import annotations

from exam_rag.utils import strip_markup


def test_strip_markup_removes_markdown_markers():
    assert strip_markup("## Heading **bold** text") == "Heading bold text"
