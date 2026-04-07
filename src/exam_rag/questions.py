from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .parsers import parse_document
from .router import extract_options, route_question
from .types import QuestionItem
from .utils import normalize_whitespace


QUESTION_COLUMNS = ("question", "prompt", "text", "raw_text")
ID_COLUMNS = ("question_id", "id", "qid")
OPTION_COLUMNS = ("option_a", "option_b", "option_c", "option_d", "a", "b", "c", "d")
COMBINED_OPTION_COLUMNS = ("options", "choices", "answers", "answer_options")
QUESTION_START_RE = re.compile(r"^(Q?\d+|Question\s+\d+)[\).\:\-]?\s+.+$", flags=re.IGNORECASE)


def _pick_first(payload: dict[str, str], columns: tuple[str, ...]) -> str | None:
    lowered = {key.lower(): value for key, value in payload.items()}
    for column in columns:
        value = lowered.get(column)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _collect_options(payload: dict[str, str]) -> list[str] | None:
    lowered = {key.lower(): value for key, value in payload.items()}
    options = [str(lowered[column]).strip() for column in OPTION_COLUMNS if column in lowered and str(lowered[column]).strip()]
    return options or None


def _collect_combined_options(payload: dict[str, str]) -> list[str] | None:
    lowered = {key.lower(): value for key, value in payload.items()}
    raw = None
    for column in COMBINED_OPTION_COLUMNS:
        value = lowered.get(column)
        if value is not None and str(value).strip():
            raw = str(value).strip()
            break
    if not raw:
        return None

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            options = [normalize_whitespace(str(item)) for item in parsed if normalize_whitespace(str(item))]
            return options or None
    except json.JSONDecodeError:
        pass

    normalized = raw.replace("\\n", "\n")
    if "\n" in normalized:
        parts = [normalize_whitespace(part) for part in normalized.splitlines() if normalize_whitespace(part)]
        if len(parts) >= 2:
            cleaned = [_strip_option_prefix(part) for part in parts]
            return cleaned or None

    for separator in (" | ", "|", ";", " / "):
        if separator in normalized:
            parts = [normalize_whitespace(part) for part in normalized.split(separator) if normalize_whitespace(part)]
            if len(parts) >= 2:
                cleaned = [_strip_option_prefix(part) for part in parts]
                return cleaned or None

    extracted = extract_options(raw)
    if extracted:
        return extracted
    return None


def _strip_option_prefix(text: str) -> str:
    match = re.match(r"^\s*([A-D]|[1-9])[\)\.\:]?\s+(.+)$", text)
    return normalize_whitespace(match.group(2)) if match else normalize_whitespace(text)


def _strip_option_lines(text: str) -> str:
    kept_lines: list[str] = []
    for line in text.splitlines():
        if re.match(r"^\s*([A-D]|[1-4])[\)\.\:]?\s+.+$", line.strip()):
            continue
        kept_lines.append(line)
    return normalize_whitespace("\n".join(kept_lines))


def _question_from_block(question_id: str, raw_block: str, language_override: str | None = None) -> QuestionItem:
    text = normalize_whitespace(raw_block)
    options = extract_options(raw_block)
    stem = _strip_option_lines(raw_block) if options else text
    language, detected_type, parsed_options = route_question(stem if options else raw_block, language_override=language_override)
    final_options = options or parsed_options
    if final_options:
        detected_type = "multiple_choice"
    return QuestionItem(
        question_id=question_id,
        raw_text=stem,
        detected_language=language,
        detected_type=detected_type,
        options=final_options,
    )


def _load_block_questions_from_lines(lines: list[str], path: Path, language_override: str | None = None) -> list[QuestionItem]:
    blocks: list[str] = []
    current_lines: list[str] = []
    for line in (normalize_whitespace(line) for line in lines):
        if not line:
            if current_lines:
                blocks.append("\n".join(current_lines))
                current_lines = []
            continue
        if QUESTION_START_RE.match(line) and current_lines:
            blocks.append("\n".join(current_lines))
            current_lines = [line]
            continue
        current_lines.append(line)
    if current_lines:
        blocks.append("\n".join(current_lines))
    return _load_block_questions_from_text("\n\n".join(blocks), path, language_override=language_override)


def _load_block_questions_from_text(text: str, path: Path, language_override: str | None = None) -> list[QuestionItem]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    if not blocks:
        blocks = [line.strip() for line in text.splitlines() if line.strip()]
    questions: list[QuestionItem] = []
    for index, block in enumerate(blocks, start=1):
        first_line = block.splitlines()[0]
        id_match = re.match(r"^(Q?\d+)[\).\:\-]?\s+(.*)$", first_line.strip(), flags=re.IGNORECASE)
        if id_match:
            question_id = id_match.group(1)
            if len(block.splitlines()) == 1:
                body = id_match.group(2)
            else:
                body = id_match.group(2) + "\n" + "\n".join(block.splitlines()[1:])
        else:
            question_id = str(index)
            body = block
        question = _question_from_block(question_id, body, language_override=language_override)
        question.metadata["source_path"] = str(path)
        questions.append(question)
    return questions


def load_questions(path: Path, language_override: str | None = None) -> list[QuestionItem]:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            questions: list[QuestionItem] = []
            for index, row in enumerate(reader, start=1):
                text = _pick_first(row, QUESTION_COLUMNS)
                if not text:
                    continue
                question_id = _pick_first(row, ID_COLUMNS) or str(index)
                options = _collect_options(row) or _collect_combined_options(row)
                language, detected_type, parsed_options = route_question(text, language_override=language_override)
                final_options = options or parsed_options
                if final_options:
                    detected_type = "multiple_choice"
                questions.append(
                    QuestionItem(
                        question_id=question_id,
                        raw_text=normalize_whitespace(text),
                        detected_language=language,
                        detected_type=detected_type,
                        options=final_options,
                        metadata={"source_path": str(path)},
                    )
                )
            return questions
    if suffix == ".jsonl":
        questions: list[QuestionItem] = []
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle, start=1):
                payload = json.loads(line)
                text = payload.get("question") or payload.get("text") or payload.get("prompt")
                if not text:
                    continue
                options = payload.get("options")
                if isinstance(options, str):
                    options = _collect_combined_options({"options": options})
                language, detected_type, parsed_options = route_question(text, language_override=language_override)
                final_options = options or parsed_options
                if final_options:
                    detected_type = "multiple_choice"
                questions.append(
                    QuestionItem(
                        question_id=str(payload.get("question_id") or payload.get("id") or index),
                        raw_text=normalize_whitespace(text),
                        detected_language=language,
                        detected_type=detected_type,
                        options=final_options,
                        metadata={"source_path": str(path)},
                    )
                )
        return questions
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
        if isinstance(payload, list):
            questions: list[QuestionItem] = []
            for index, item in enumerate(payload, start=1):
                if not isinstance(item, dict):
                    continue
                text = item.get("question") or item.get("text") or item.get("prompt")
                if not text:
                    continue
                direct_options = []
                for key in ("A", "B", "C", "D", "a", "b", "c", "d"):
                    value = item.get(key)
                    if value is not None and normalize_whitespace(str(value)):
                        direct_options.append(normalize_whitespace(str(value)))
                options = direct_options or item.get("options")
                if isinstance(options, str):
                    options = _collect_combined_options({"options": options})
                if not isinstance(options, list):
                    options = None
                metadata = {"source_path": str(path)}
                if "answer" in item:
                    metadata["expected_answer"] = item.get("answer")
                question = QuestionItem(
                    question_id=str(item.get("question_id") or item.get("id") or index),
                    raw_text=normalize_whitespace(str(text)),
                    detected_language=language_override or "vi",
                    detected_type="multiple_choice" if options else route_question(str(text), language_override=language_override)[1],
                    options=options,
                    metadata=metadata,
                )
                if not options:
                    language, detected_type, parsed_options = route_question(str(text), language_override=language_override)
                    question.detected_language = language
                    question.detected_type = detected_type
                    question.options = parsed_options
                questions.append(question)
            return questions
    if suffix in {".txt", ".docx", ".pdf"}:
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
            return _load_block_questions_from_text(text, path, language_override=language_override)
        sections = parse_document(path)
        return _load_block_questions_from_lines([section.text for section in sections], path, language_override=language_override)

    text = path.read_text(encoding="utf-8", errors="ignore")
    return _load_block_questions_from_text(text, path, language_override=language_override)
