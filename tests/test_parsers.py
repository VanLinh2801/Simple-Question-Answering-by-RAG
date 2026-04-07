from __future__ import annotations

import sys
import types

from docx import Document

from exam_rag.config import AppConfig
from exam_rag.parsers import parse_docx_file, parse_exam_documents, parse_json_knowledge_file, parse_pdf_file

from conftest import write_minimal_pdf


def test_parse_mixed_documents_and_malformed_file(tmp_path):
    (tmp_path / "notes.txt").write_text("Alpha facts.\n\nBeta facts.", encoding="utf-8")

    doc = Document()
    doc.add_paragraph("Gamma details from docx.")
    doc.save(tmp_path / "lesson.docx")

    write_minimal_pdf(tmp_path / "slides.pdf", "Delta from pdf")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF broken")

    sections, warnings = parse_exam_documents(tmp_path)

    combined = " ".join(section.text for section in sections)
    assert "Alpha facts" in combined
    assert "Gamma details from docx" in combined
    assert "Delta from pdf" in combined
    assert any("broken.pdf" in warning for warning in warnings)


def test_parse_docx_preserves_heading_list_and_table_metadata(tmp_path):
    path = tmp_path / "lesson.docx"
    doc = Document()
    doc.add_heading("Model Families", level=1)
    bullet = doc.add_paragraph("Random Forest")
    bullet.style = "List Bullet"
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Meaning"
    table.rows[1].cells[0].text = "AUC-ROC"
    table.rows[1].cells[1].text = "Ranking quality"
    doc.save(path)

    sections = parse_docx_file(path, config=AppConfig())

    assert any(section.metadata and section.metadata.get("section_type") == "heading" for section in sections)
    assert any(section.metadata and section.metadata.get("section_type") == "list_item" for section in sections)
    table_rows = [section for section in sections if section.metadata and section.metadata.get("section_type") == "table_row"]
    assert table_rows
    assert "Metric: AUC-ROC" in table_rows[0].text


def test_parse_pdf_file_falls_back_to_pypdf_when_pymupdf_fails(tmp_path, monkeypatch):
    pdf_path = tmp_path / "slides.pdf"
    write_minimal_pdf(pdf_path, "Fallback pdf text")
    config = AppConfig(pdf_parser_backend="pymupdf", pdf_parser_fallback=True)

    fake_fitz = types.SimpleNamespace(open=lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    sections = parse_pdf_file(pdf_path, config=config)

    assert any("Fallback pdf text" in section.text for section in sections)
    assert all(section.metadata and section.metadata.get("parser_backend") == "pypdf" for section in sections)


def test_parse_pdf_file_uses_pymupdf_blocks_when_available(tmp_path, monkeypatch):
    pdf_path = tmp_path / "slides.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    class FakePage:
        def get_text(self, kind: str):
            assert kind == "blocks"
            return [
                (0.0, 10.0, 100.0, 20.0, "Repeated Header", 0, 0),
                (0.0, 20.0, 100.0, 40.0, "AUC-ROC: Area under curve", 1, 0),
            ]

    class FakeDocument:
        def __iter__(self):
            return iter([FakePage(), FakePage()])

    fake_fitz = types.SimpleNamespace(open=lambda _: FakeDocument())
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    sections = parse_pdf_file(pdf_path, config=AppConfig(pdf_parser_backend="pymupdf", pdf_parser_fallback=False))

    assert len(sections) == 2
    assert all(section.metadata and section.metadata.get("parser_backend") == "pymupdf" for section in sections)
    assert all("Repeated Header" not in section.text for section in sections)


def test_parse_json_knowledge_file_supports_ndjson_records(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(
        "\n".join(
            [
                '{"id":"D1","title":"Điều 1. Khái niệm","content":"Vận tải đa phương thức là việc vận chuyển bằng ít nhất hai phương thức.","source_file":"law1.html","demuc_name":"Đường bộ","chude_name":"Giao thông","metadata":{"source_info":"Nguồn A","cross_refs":["X1"]}}',
                '{"id":"D2","title":"Điều 2. Điều kiện","content":"Phải đáp ứng điều kiện kinh doanh theo quy định.","source_file":"law2.html","demuc_name":"Đường bộ","chude_name":"Giao thông","metadata":{"source_info":"Nguồn B","cross_refs":[]}}',
            ]
        ),
        encoding="utf-8",
    )

    sections = parse_json_knowledge_file(path)

    assert sections
    assert any(section.metadata and section.metadata.get("record_id") == "D1" for section in sections)
    assert any("Vận tải đa phương thức" in section.text for section in sections)
    assert any(section.metadata and section.metadata.get("parser_backend") == "json_record" for section in sections)


def test_parse_json_knowledge_file_splits_legal_enumerations(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(
        '{"id":"D1","title":"Điều 1. Nghĩa vụ","content":"1. Cá nhân phải chấp hành quy định.\\n2. Tổ chức phải bảo đảm an toàn.\\na) Thực hiện báo cáo.\\nb) Lưu trữ hồ sơ.","source_file":"law.html","demuc_name":"An toàn","chude_name":"Xã hội","metadata":{"source_info":"Nguồn A","cross_refs":[]}}',
        encoding="utf-8",
    )

    sections = parse_json_knowledge_file(path)

    paragraph_sections = [section for section in sections if section.metadata and section.metadata.get("section_type") == "paragraph"]
    assert len(paragraph_sections) >= 4
    assert any("1. Cá nhân phải chấp hành quy định." in section.text for section in paragraph_sections)
    assert any("b) Lưu trữ hồ sơ." in section.text for section in paragraph_sections)
