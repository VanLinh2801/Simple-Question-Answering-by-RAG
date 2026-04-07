from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import AppConfig
from .providers import ProviderManager
from .types import DocumentChunk, RetrievedEvidence
from .utils import clamp, ensure_dir, read_json, read_jsonl, reciprocal_rank, tokenize, write_json, write_jsonl


@dataclass(slots=True)
class CorpusArtifacts:
    chunks: list[DocumentChunk]
    embeddings: np.ndarray
    manifest: dict


class CorpusStore:
    def __init__(self, exam_dir: Path, config: AppConfig) -> None:
        self.exam_dir = exam_dir
        self.root = ensure_dir(config.work_dir_for(exam_dir))
        self.index_dir = ensure_dir(self.root / "index" / config.chunking.strategy)
        self.runs_dir = ensure_dir(self.root / "runs")

    def save_index(self, chunks: list[DocumentChunk], embeddings: list[list[float]], manifest: dict) -> None:
        write_jsonl(self.index_dir / "chunks.jsonl", (chunk.to_dict() for chunk in chunks))
        np.save(self.index_dir / "embeddings.npy", np.array(embeddings, dtype=np.float32))
        write_json(self.index_dir / "manifest.json", manifest)

    def load_index(self) -> CorpusArtifacts:
        chunks = [DocumentChunk.from_dict(row) for row in read_jsonl(self.index_dir / "chunks.jsonl")]
        embeddings = np.load(self.index_dir / "embeddings.npy")
        manifest = read_json(self.index_dir / "manifest.json")
        return CorpusArtifacts(chunks=chunks, embeddings=embeddings, manifest=manifest)

    def has_index(self) -> bool:
        return (self.index_dir / "chunks.jsonl").exists() and (self.index_dir / "embeddings.npy").exists()

    def create_run_dir(self) -> Path:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        candidate = self.runs_dir / timestamp
        suffix = 1
        while candidate.exists():
            candidate = self.runs_dir / f"{timestamp}_{suffix}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=False)
        return candidate


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(text) for text in texts]
        self.doc_lengths = [len(doc) for doc in self.documents]
        self.avg_doc_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.term_document_frequency: dict[str, int] = {}
        for doc in self.documents:
            for token in set(doc):
                self.term_document_frequency[token] = self.term_document_frequency.get(token, 0) + 1

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        query_tokens = tokenize(query)
        scores: list[tuple[int, float]] = []
        if not query_tokens:
            return scores
        total_docs = max(1, len(self.documents))
        for index, doc_tokens in enumerate(self.documents):
            tf: dict[str, int] = {}
            for token in doc_tokens:
                tf[token] = tf.get(token, 0) + 1
            doc_length = self.doc_lengths[index]
            score = 0.0
            for token in query_tokens:
                if token not in tf:
                    continue
                df = self.term_document_frequency.get(token, 0)
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                numerator = tf[token] * (self.k1 + 1)
                denominator = tf[token] + self.k1 * (1 - self.b + self.b * doc_length / max(1.0, self.avg_doc_length))
                score += idf * (numerator / denominator)
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


class BaseReranker(Protocol):
    name: str

    def score(
        self,
        query: str,
        chunks: list[DocumentChunk],
        base_scores: dict[int, dict[str, float]],
        language: str,
        preferred_provider_names: list[str] | None = None,
    ) -> list[tuple[int, float]]:
        raise NotImplementedError


class HeuristicReranker:
    name = "heuristic"

    def score(
        self,
        query: str,
        chunks: list[DocumentChunk],
        base_scores: dict[int, dict[str, float]],
        language: str,
        preferred_provider_names: list[str] | None = None,
    ) -> list[tuple[int, float]]:
        query_tokens = set(tokenize(query))
        reranked: list[tuple[int, float]] = []
        for index, scores in base_scores.items():
            chunk = chunks[index]
            chunk_tokens = set(tokenize(chunk.text))
            overlap = len(query_tokens & chunk_tokens) / max(1, len(query_tokens))
            lexical_component = clamp(scores["lexical"] / 8.0)
            dense_component = clamp((scores["dense"] + 1.0) / 2.0)
            rerank_score = clamp(0.4 * scores["fused"] * 50 + 0.3 * overlap + 0.2 * lexical_component + 0.1 * dense_component)
            reranked.append((index, rerank_score))
        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked


class ProviderReranker:
    name = "provider"

    def __init__(self, provider_manager: ProviderManager) -> None:
        self.provider_manager = provider_manager

    def score(
        self,
        query: str,
        chunks: list[DocumentChunk],
        base_scores: dict[int, dict[str, float]],
        language: str,
        preferred_provider_names: list[str] | None = None,
    ) -> list[tuple[int, float]]:
        ranked_candidates = sorted(base_scores.items(), key=lambda item: item[1]["fused"], reverse=True)
        ordered_indices = [index for index, _ in ranked_candidates]
        candidate_texts = [chunks[index].text for index in ordered_indices]
        response = self.provider_manager.rerank(query, candidate_texts, language, preferred_names=preferred_provider_names)
        model_scores = response.metadata.get("scores", [])
        reranked: list[tuple[int, float]] = []
        for pos, index in enumerate(ordered_indices):
            scores = base_scores[index]
            model_component = clamp(float(model_scores[pos])) if pos < len(model_scores) else 0.0
            lexical_component = clamp(scores["lexical"] / 8.0)
            dense_component = clamp((scores["dense"] + 1.0) / 2.0)
            score = clamp(0.5 * model_component + 0.2 * scores["fused"] * 50 + 0.15 * lexical_component + 0.15 * dense_component)
            reranked.append((index, score))
        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked


class HybridRetriever:
    def __init__(self, artifacts: CorpusArtifacts, config: AppConfig, provider_manager: ProviderManager | None = None) -> None:
        self.artifacts = artifacts
        self.config = config
        self.bm25 = BM25Index([chunk.text for chunk in artifacts.chunks])
        self.provider_manager = provider_manager

    def _select_reranker(self) -> BaseReranker:
        strategy = self.config.retrieval.reranker_strategy
        if strategy == "provider" and self.provider_manager is not None:
            return ProviderReranker(self.provider_manager)
        return HeuristicReranker()

    def _dense_search(self, query_vector: list[float], top_k: int) -> list[tuple[int, float]]:
        if self.artifacts.embeddings.size == 0:
            return []
        matrix = self.artifacts.embeddings
        query = np.array(query_vector, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
            return []
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []
        matrix_norms = np.linalg.norm(matrix, axis=1)
        scores = np.divide(matrix @ query, matrix_norms * query_norm, out=np.zeros_like(matrix_norms), where=matrix_norms != 0)
        ranked = sorted(enumerate(scores.tolist()), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def search(
        self,
        query: str,
        query_vector: list[float] | None = None,
        language: str = "en",
        preferred_provider_names: list[str] | None = None,
        retrieval_mode: str = "hybrid",
    ) -> list[RetrievedEvidence]:
        lexical_hits = self.bm25.search(query, self.config.retrieval.top_k_lexical)
        dense_hits = []
        if retrieval_mode != "local_fast" and query_vector is not None:
            dense_hits = self._dense_search(query_vector, self.config.retrieval.top_k_dense)

        fused: dict[int, dict[str, float]] = {}
        for rank, (index, score) in enumerate(lexical_hits, start=1):
            bucket = fused.setdefault(index, {"lexical": 0.0, "dense": 0.0, "fused": 0.0})
            bucket["lexical"] = score
            bucket["fused"] += reciprocal_rank(rank)
        for rank, (index, score) in enumerate(dense_hits, start=1):
            bucket = fused.setdefault(index, {"lexical": 0.0, "dense": 0.0, "fused": 0.0})
            bucket["dense"] = score
            bucket["fused"] += reciprocal_rank(rank)

        reranker = self._select_reranker()
        reranked = reranker.score(query, self.artifacts.chunks, fused, language, preferred_provider_names=preferred_provider_names)
        return [
            RetrievedEvidence(
                chunk_id=self.artifacts.chunks[index].chunk_id,
                text=self.artifacts.chunks[index].text,
                source_path=self.artifacts.chunks[index].source_path,
                location=self.artifacts.chunks[index].location,
                fused_score=fused[index]["fused"],
                rerank_score=rerank_score,
                lexical_score=fused[index]["lexical"],
                dense_score=fused[index]["dense"],
                reranker_used=reranker.name,
                metadata=dict(self.artifacts.chunks[index].metadata or {}),
            )
            for index, rerank_score in reranked[: self.config.retrieval.top_k_reranked]
        ]


def build_manifest(chunks: list[DocumentChunk], embedding_strategy: str, chunking_config: dict, warnings: list[str]) -> dict:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "chunk_count": len(chunks),
        "embedding_strategy": embedding_strategy,
        "chunking_strategy": chunking_config.get("strategy"),
        "chunking_config": chunking_config,
        "warnings": warnings,
    }
