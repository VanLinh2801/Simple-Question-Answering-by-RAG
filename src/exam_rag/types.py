from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    source_path: str
    location: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DocumentChunk":
        return cls(**payload)


@dataclass(slots=True)
class QuestionItem:
    question_id: str
    raw_text: str
    detected_language: str
    detected_type: str
    options: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "QuestionItem":
        return cls(**payload)


@dataclass(slots=True)
class RetrievedEvidence:
    chunk_id: str
    text: str
    source_path: str
    location: str
    fused_score: float
    rerank_score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0
    reranker_used: str = "heuristic"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RetrievedEvidence":
        return cls(**payload)


@dataclass(slots=True)
class AnswerResult:
    question_id: str
    final_answer: str
    confidence: float
    answer_mode: str
    provider_used: str
    review_flag: bool
    review_reason: str | None = None
    verification_status: str | None = None
    detected_language: str | None = None
    detected_type: str | None = None
    evidence: list[RetrievedEvidence] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["evidence"] = [item.to_dict() for item in self.evidence]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnswerResult":
        evidence = [RetrievedEvidence.from_dict(item) for item in payload.get("evidence", [])]
        new_payload = dict(payload)
        new_payload["evidence"] = evidence
        return cls(**new_payload)
