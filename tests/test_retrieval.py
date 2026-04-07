from __future__ import annotations

import numpy as np

from exam_rag.config import AppConfig, RetrievalConfig
from exam_rag.retrieval import CorpusArtifacts, HybridRetriever
from exam_rag.types import DocumentChunk


def test_hybrid_retrieval_returns_relevant_chunk():
    config = AppConfig(retrieval=RetrievalConfig(top_k_lexical=5, top_k_dense=5, top_k_reranked=3))
    chunks = [
        DocumentChunk(chunk_id="1", doc_id="d1", source_path="a.txt", location="p1", text="The mitochondria is the powerhouse of the cell."),
        DocumentChunk(chunk_id="2", doc_id="d2", source_path="b.txt", location="p1", text="Mars is often called the red planet in astronomy."),
        DocumentChunk(chunk_id="3", doc_id="d3", source_path="c.txt", location="p1", text="RAG combines retrieval with generation."),
    ]
    embeddings = np.array(
        [
            [0.1, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.1, 0.8],
        ],
        dtype=np.float32,
    )
    retriever = HybridRetriever(CorpusArtifacts(chunks=chunks, embeddings=embeddings, manifest={}), config)
    evidence = retriever.search("Which planet is called the red planet?", query_vector=[1.0, 0.0, 0.0])
    assert evidence
    assert evidence[0].chunk_id == "2"


class StubProviderManager:
    def rerank(self, query, candidates, language, preferred_names=None):
        scores = [0.1 for _ in candidates]
        scores[1] = 0.95
        from exam_rag.providers import ProviderResponse

        return ProviderResponse(text="reranked", provider_name="stub", confidence=0.9, metadata={"scores": scores})


def test_provider_reranker_changes_order_deterministically():
    config = AppConfig(retrieval=RetrievalConfig(reranker_strategy="provider", top_k_lexical=5, top_k_dense=0, top_k_reranked=2))
    chunks = [
        DocumentChunk(chunk_id="1", doc_id="d1", source_path="a.txt", location="p1", text="Paris is the capital of France and a major city."),
        DocumentChunk(chunk_id="2", doc_id="d2", source_path="b.txt", location="p1", text="France has Paris as its capital and administrative center."),
    ]
    embeddings = np.zeros((2, 2), dtype=np.float32)
    retriever = HybridRetriever(CorpusArtifacts(chunks=chunks, embeddings=embeddings, manifest={}), config, provider_manager=StubProviderManager())
    evidence = retriever.search("What is the capital of France?", query_vector=None, language="en")
    assert evidence[0].chunk_id == "2"
    assert evidence[0].reranker_used == "provider"


def test_retrieval_preserves_chunk_metadata_in_evidence():
    config = AppConfig(retrieval=RetrievalConfig(top_k_lexical=3, top_k_dense=0, top_k_reranked=2))
    chunks = [
        DocumentChunk(
            chunk_id="1",
            doc_id="d1",
            source_path="law.json",
            location="record:R1#paragraph:1",
            text="Người điều khiển phương tiện phải có giấy phép lái xe hợp lệ.",
            metadata={"record_id": "R1", "record_title": "Điều 1", "demuc_name": "Giao thông", "chude_name": "Đường bộ"},
        ),
    ]
    embeddings = np.zeros((1, 2), dtype=np.float32)
    retriever = HybridRetriever(CorpusArtifacts(chunks=chunks, embeddings=embeddings, manifest={}), config)

    evidence = retriever.search("Giấy phép lái xe hợp lệ là gì?", query_vector=None, language="vi")

    assert evidence
    assert evidence[0].metadata["record_id"] == "R1"
    assert evidence[0].metadata["demuc_name"] == "Giao thông"
