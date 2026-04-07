from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Sequence


WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
VIETNAMESE_CHAR_RE = re.compile(
    r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    flags=re.IGNORECASE,
)


def stable_id(*parts: str) -> str:
    hasher = hashlib.sha1()
    for part in parts:
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\x1f")
    return hasher.hexdigest()[:16]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(text)]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_markup(text: str) -> str:
    cleaned = text.replace("**", "").replace("__", "")
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"\s*#{1,6}\s*", " ", cleaned)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = cleaned.replace("* ", "").replace("- ", "")
    return normalize_whitespace(cleaned)


def detect_language(text: str) -> str:
    lowered = text.lower()
    vietnamese_markers = {
        "câu",
        "điều",
        "không",
        "nào",
        "trình",
        "bày",
        "hãy",
        "và",
    }
    english_markers = {
        "which",
        "what",
        "when",
        "where",
        "explain",
        "describe",
        "following",
        "true",
    }
    if VIETNAMESE_CHAR_RE.search(lowered):
        return "vi"
    vi_hits = sum(1 for word in vietnamese_markers if word in lowered)
    en_hits = sum(1 for word in english_markers if word in lowered)
    return "vi" if vi_hits > en_hits else "en"


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def reciprocal_rank(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def dedupe_keep_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def monotonic_seconds() -> float:
    return time.perf_counter()
