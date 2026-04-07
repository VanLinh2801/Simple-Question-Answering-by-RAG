from __future__ import annotations

import csv
import json
from docx import Document

from exam_rag.questions import load_questions

from conftest import write_minimal_pdf


def test_load_questions_from_docx(tmp_path):
    path = tmp_path / "questions.docx"
    doc = Document()
    doc.add_paragraph("Q1 Which city is the capital of France?")
    doc.add_paragraph("A. Berlin")
    doc.add_paragraph("B. Paris")
    doc.add_paragraph("C. Madrid")
    doc.add_paragraph("")
    doc.add_paragraph("Q2 Hãy trình bày vai trò của bộ nhớ đệm trong hệ thống RAG.")
    doc.save(path)

    questions = load_questions(path)

    assert len(questions) == 2
    assert questions[0].detected_type == "multiple_choice"
    assert questions[0].options == ["Berlin", "Paris", "Madrid"]
    assert questions[1].detected_language == "vi"
    assert questions[1].detected_type == "long_answer"


def test_load_questions_from_pdf(tmp_path):
    path = tmp_path / "questions.pdf"
    write_minimal_pdf(path, "Q1 Which planet is called the red planet?")

    questions = load_questions(path)

    assert len(questions) == 1
    assert questions[0].question_id == "Q1"
    assert questions[0].detected_language == "en"
    assert questions[0].detected_type == "short_answer"


def test_load_questions_from_csv_with_single_options_column(tmp_path):
    path = tmp_path / "questions.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question", "options"])
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "1",
                "question": "Which city is the capital of France?",
                "options": "A. Berlin | B. Paris | C. Madrid",
            }
        )

    questions = load_questions(path)

    assert len(questions) == 1
    assert questions[0].detected_type == "multiple_choice"
    assert questions[0].options == ["Berlin", "Paris", "Madrid"]


def test_load_questions_from_jsonl_with_stringified_options(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        '{"question_id":"1","question":"Which planet is called the red planet?","options":"[\\"Venus\\", \\"Mars\\", \\"Jupiter\\"]"}\n',
        encoding="utf-8",
    )

    questions = load_questions(path)

    assert len(questions) == 1
    assert questions[0].detected_type == "multiple_choice"
    assert questions[0].options == ["Venus", "Mars", "Jupiter"]


def test_load_questions_from_json_array_with_abcd_schema(tmp_path):
    path = tmp_path / "questions.json"
    payload = [
        {
            "id": 1,
            "question": "Theo luật, điều kiện tối thiểu là gì?",
            "A": "Phương án 1",
            "B": "Phương án 2",
            "C": "Phương án 3",
            "D": "Phương án 4",
            "answer": "",
        }
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    questions = load_questions(path)

    assert len(questions) == 1
    assert questions[0].question_id == "1"
    assert questions[0].detected_language == "vi"
    assert questions[0].detected_type == "multiple_choice"
    assert questions[0].options == ["Phương án 1", "Phương án 2", "Phương án 3", "Phương án 4"]
    assert questions[0].metadata["expected_answer"] == ""
