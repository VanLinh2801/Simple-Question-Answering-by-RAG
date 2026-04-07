from __future__ import annotations

from exam_rag.router import route_question


def test_route_english_multiple_choice_question():
    language, detected_type, options = route_question(
        "Which planet is known as the Red Planet?\nA. Venus\nB. Mars\nC. Jupiter\nD. Saturn"
    )
    assert language == "en"
    assert detected_type == "multiple_choice"
    assert options == ["Venus", "Mars", "Jupiter", "Saturn"]


def test_route_vietnamese_long_answer_question():
    language, detected_type, options = route_question("Hãy trình bày vai trò của bộ nhớ đệm trong hệ thống RAG.")
    assert language == "vi"
    assert detected_type == "long_answer"
    assert options is None
