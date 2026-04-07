from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Iterable

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from .config import AppConfig
from .chunking import ParsedSection
from .utils import normalize_whitespace, stable_id


SUPPORTED_DOCUMENT_SUFFIXES = {".pdf", ".docx", ".txt", ".json", ".jsonl"}

_PAGE_NUMBER_RE = re.compile(r"^\s*(page\s+)?\d+\s*$", flags=re.IGNORECASE)
_HEADING_STYLE_RE = re.compile(r"heading\s*(\d+)", flags=re.IGNORECASE)
_LEGAL_SPLIT_RE = re.compile(r"(?m)(?=^\s*(?:\d+[.)]|[a-zA-Z][.)]|[-•]))")


def _clean_parser_text(text: str) -> str:
    normalized_lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = normalize_whitespace(raw_line)
        if not line:
            if normalized_lines and normalized_lines[-1] != "":
                normalized_lines.append("")
            continue
        if _PAGE_NUMBER_RE.match(line):
            continue
        if normalized_lines and normalized_lines[-1] and not normalized_lines[-1].endswith((".", ":", ";", "?", "!")):
            normalized_lines[-1] = f"{normalized_lines[-1]} {line}"
        else:
            normalized_lines.append(line)
    return normalize_whitespace("\n".join(part for part in normalized_lines if part != ""))


def _make_section(source_path: str, location: str, text: str, **metadata: Any) -> ParsedSection | None:
    cleaned = _clean_parser_text(text)
    if not cleaned:
        return None
    return ParsedSection(source_path=source_path, location=location, text=cleaned, metadata=metadata or {})


def _split_record_content(source_path: str, base_location: str, title: str, content: str, metadata: dict[str, Any]) -> list[ParsedSection]:
    title_clean = _clean_parser_text(title)
    content_clean = _clean_parser_text(content)
    sections: list[ParsedSection] = []
    if title_clean:
        heading = _make_section(
            source_path,
            f"{base_location}#title",
            title_clean,
            **(metadata | {"section_type": "heading", "record_title": title_clean}),
        )
        if heading is not None:
            sections.append(heading)
    paragraphs = _split_legal_record_units(content)
    if not paragraphs and content_clean:
        paragraphs = [content_clean]
    for index, paragraph in enumerate(paragraphs, start=1):
        paragraph_text = paragraph
        if index == 1 and title_clean and content_clean.lower().startswith(title_clean.lower()):
            paragraph_text = normalize_whitespace(content_clean[len(title_clean) :])
        section = _make_section(
            source_path,
            f"{base_location}#paragraph:{index}",
            paragraph_text,
            **(metadata | {"section_type": "paragraph", "paragraph_index": index, "record_title": title_clean}),
        )
        if section is not None:
            sections.append(section)
    if not sections:
        combined = _make_section(
            source_path,
            base_location,
            "\n\n".join(part for part in [title_clean, content_clean] if part),
            **(metadata | {"section_type": "paragraph", "record_title": title_clean}),
        )
        if combined is not None:
            sections.append(combined)
    return sections


def _split_legal_record_units(content: str) -> list[str]:
    paragraphs = [part for part in re.split(r"\n\s*\n", content) if normalize_whitespace(part)]
    units: list[str] = []
    for paragraph in paragraphs:
        normalized = normalize_whitespace(paragraph)
        if not normalized:
            continue
        pieces = [normalize_whitespace(part) for part in _LEGAL_SPLIT_RE.split(paragraph) if normalize_whitespace(part)]
        if len(pieces) >= 2:
            units.extend(pieces)
        else:
            units.append(normalized)
    return units


def _record_to_sections(source_path: str, record: dict[str, Any], index: int) -> list[ParsedSection]:
    record_id = normalize_whitespace(str(record.get("id") or index))
    title = str(record.get("title") or "")
    content = str(record.get("content") or "")
    metadata = record.get("metadata")
    source_metadata = metadata if isinstance(metadata, dict) else {}
    parser_metadata: dict[str, Any] = {
        "parser_backend": "json_record",
        "record_id": record_id,
        "source_file": record.get("source_file"),
        "demuc_name": record.get("demuc_name"),
        "chude_name": record.get("chude_name"),
        "source_info": source_metadata.get("source_info"),
        "cross_refs": source_metadata.get("cross_refs", []),
    }
    return _split_record_content(source_path, f"record:{record_id}", title, content, parser_metadata)


def parse_json_knowledge_file(path: Path) -> list[ParsedSection]:
    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    stripped = text.lstrip()
    sections: list[ParsedSection] = []
    if stripped.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            return []
        for index, record in enumerate(payload, start=1):
            if isinstance(record, dict):
                sections.extend(_record_to_sections(str(path), record, index))
        return sections

    for index, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            sections.extend(_record_to_sections(str(path), record, index))
    return sections


def discover_document_paths(exam_dir: Path, ignore_paths: set[Path] | None = None) -> list[Path]:
    ignore_paths = {path.resolve() for path in (ignore_paths or set())}
    paths: list[Path] = []
    for path in sorted(exam_dir.rglob("*")):
        if not path.is_file():
            continue
        if ".exam_rag" in path.parts:
            continue
        if path.resolve() in ignore_paths:
            continue
        if path.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
            continue
        paths.append(path)
    return paths


def parse_text_file(path: Path) -> list[ParsedSection]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paragraphs = [block for block in text.split("\n\n")]
    sections: list[ParsedSection] = []
    for index, paragraph in enumerate(paragraphs, start=1):
        section = _make_section(
            str(path),
            f"paragraph:{index}",
            paragraph,
            section_type="paragraph",
            parser_backend="text",
            paragraph_index=index,
        )
        if section is not None:
            sections.append(section)
    return sections


def _iter_docx_blocks(document: DocxDocument) -> Iterable[Paragraph | Table]:
    for child in document.element.body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, document)
        elif child.tag.endswith("}tbl"):
            yield Table(child, document)


def _heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None
    match = _HEADING_STYLE_RE.search(style_name)
    return int(match.group(1)) if match else None


def _is_list_style(style_name: str | None) -> bool:
    if not style_name:
        return False
    lowered = style_name.lower()
    return "list" in lowered or "bullet" in lowered or "number" in lowered


def _table_row_text(cells: list[str]) -> str:
    nonempty = [normalize_whitespace(cell) for cell in cells if normalize_whitespace(cell)]
    if not nonempty:
        return ""
    return " | ".join(nonempty)


def parse_docx_file(path: Path, config: AppConfig | None = None) -> list[ParsedSection]:
    document = DocxDocument(str(path))
    config = config or AppConfig()
    sections: list[ParsedSection] = []
    paragraph_index = 1
    heading_index = 1
    list_index = 1
    table_index = 1
    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            style_name = getattr(block.style, "name", None)
            text = block.text or ""
            heading_level = _heading_level(style_name)
            if heading_level is not None and config.docx_parse_headings:
                section = _make_section(
                    str(path),
                    f"heading:{heading_index}",
                    text,
                    section_type="heading",
                    heading_level=heading_level,
                    parser_backend="python-docx",
                    style_name=style_name,
                )
                heading_index += 1
            elif _is_list_style(style_name) and config.docx_parse_lists:
                section = _make_section(
                    str(path),
                    f"list:{list_index}",
                    text,
                    section_type="list_item",
                    parser_backend="python-docx",
                    style_name=style_name,
                )
                list_index += 1
            else:
                section = _make_section(
                    str(path),
                    f"paragraph:{paragraph_index}",
                    text,
                    section_type="paragraph",
                    parser_backend="python-docx",
                    paragraph_index=paragraph_index,
                    style_name=style_name,
                )
                paragraph_index += 1
            if section is not None:
                sections.append(section)
            continue

        if isinstance(block, Table) and config.docx_parse_tables:
            rows = [[normalize_whitespace(cell.text) for cell in row.cells] for row in block.rows]
            if not rows:
                continue
            headers = rows[0] if len(rows) > 1 else []
            has_header = len(rows) > 1 and any(headers)
            start_row = 1 if has_header else 0
            for row_index, row_cells in enumerate(rows[start_row:], start=1):
                if has_header:
                    pairs = [
                        f"{header}: {value}"
                        for header, value in zip(headers, row_cells)
                        if normalize_whitespace(header) and normalize_whitespace(value)
                    ]
                    row_text = " | ".join(pairs) if pairs else _table_row_text(row_cells)
                else:
                    row_text = _table_row_text(row_cells)
                section = _make_section(
                    str(path),
                    f"table:{table_index}#row:{row_index}",
                    row_text,
                    section_type="table_row",
                    parser_backend="python-docx",
                    table_index=table_index,
                    row_index=row_index,
                    headers=headers if has_header else [],
                )
                if section is not None:
                    sections.append(section)
            table_index += 1
    return sections


def _parse_pdf_with_pypdf(path: Path) -> list[ParsedSection]:
    reader = PdfReader(str(path))
    sections: list[ParsedSection] = []
    for index, page in enumerate(reader.pages, start=1):
        section = _make_section(
            str(path),
            f"page:{index}",
            page.extract_text() or "",
            section_type="page_block",
            parser_backend="pypdf",
            page_number=index,
            block_index=1,
        )
        if section is not None:
            sections.append(section)
    return sections


def _parse_pdf_with_pymupdf(path: Path) -> list[ParsedSection]:
    try:
        import fitz  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"PyMuPDF unavailable: {exc}") from exc

    document = fitz.open(str(path))
    raw_blocks: list[tuple[int, int, str]] = []
    for page_number, page in enumerate(document, start=1):
        blocks = page.get_text("blocks")
        ordered_blocks = sorted(blocks, key=lambda item: (round(float(item[1]), 1), round(float(item[0]), 1)))
        for block_index, block in enumerate(ordered_blocks, start=1):
            if len(block) >= 7 and int(block[6]) != 0:
                continue
            text = block[4] if len(block) >= 5 else ""
            cleaned = _clean_parser_text(text)
            if not cleaned:
                continue
            raw_blocks.append((page_number, block_index, cleaned))

    repeated = {
        text
        for text, count in Counter(text for _, _, text in raw_blocks).items()
        if count >= 2 and len(text.split()) <= 12 and ":" not in text
    }
    sections: list[ParsedSection] = []
    for page_number, block_index, text in raw_blocks:
        if text in repeated:
            continue
        section = ParsedSection(
            source_path=str(path),
            location=f"page:{page_number}#block:{block_index}",
            text=text,
            metadata={
                "section_type": "page_block",
                "parser_backend": "pymupdf",
                "page_number": page_number,
                "block_index": block_index,
            },
        )
        sections.append(section)
    return sections


def parse_pdf_file(path: Path, config: AppConfig | None = None) -> list[ParsedSection]:
    config = config or AppConfig()
    backend = (config.pdf_parser_backend or "pymupdf").lower()
    if backend == "pypdf":
        return _parse_pdf_with_pypdf(path)
    try:
        return _parse_pdf_with_pymupdf(path)
    except Exception:
        if config.pdf_parser_fallback:
            return _parse_pdf_with_pypdf(path)
        raise


def parse_document(path: Path, config: AppConfig | None = None) -> list[ParsedSection]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return parse_text_file(path)
    if suffix == ".docx":
        return parse_docx_file(path, config=config)
    if suffix == ".pdf":
        return parse_pdf_file(path, config=config)
    if suffix in {".json", ".jsonl"}:
        return parse_json_knowledge_file(path)
    return []


def parse_exam_documents(
    exam_dir: Path,
    ignore_paths: set[Path] | None = None,
    config: AppConfig | None = None,
) -> tuple[list[ParsedSection], list[str]]:
    sections: list[ParsedSection] = []
    warnings: list[str] = []
    for path in discover_document_paths(exam_dir, ignore_paths=ignore_paths):
        try:
            parsed = parse_document(path, config=config)
        except Exception as exc:  # pragma: no cover
            warnings.append(f"Failed to parse {path}: {exc}")
            continue
        if not parsed:
            warnings.append(f"No extractable text found in {path}")
            continue
        sections.extend(parsed)
    return sections, warnings


def build_doc_id(source_path: str) -> str:
    return stable_id(source_path)
