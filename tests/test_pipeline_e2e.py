from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

from docx import Document

from exam_rag.config import AppConfig, ChunkingConfig, ProviderConfig, RetrievalConfig
from exam_rag.pipeline import ExamRAGPipeline, _apply_legal_topic_boost, _extract_definition_or_list_answer, _extractive_candidates, _merge_term_query_results
from exam_rag.providers import ProviderManager, ProviderResponse
from exam_rag.retrieval import CorpusStore
from exam_rag.types import QuestionItem, RetrievedEvidence

from conftest import write_minimal_pdf


def test_end_to_end_answering_creates_submission_and_review(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "chapter1.txt").write_text(
        "Retrieval-augmented generation combines search with generation.\n\n"
        "The capital of France is Paris.\n\n"
        "Mars is the red planet.",
        encoding="utf-8",
    )

    doc = Document()
    doc.add_paragraph("Caching can reduce repeated retrieval costs in a RAG system.")
    doc.save(exam_dir / "notes.docx")

    write_minimal_pdf(exam_dir / "slides.pdf", "Paris is the capital city of France")

    questions_path = exam_dir / "questions.csv"
    with questions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question", "option_a", "option_b", "option_c"])
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "1",
                "question": "Which city is the capital of France?",
                "option_a": "Berlin",
                "option_b": "Paris",
                "option_c": "Madrid",
            }
        )
        writer.writerow({"question_id": "2", "question": "What does retrieval-augmented generation combine?"})

    config = AppConfig(retrieval=RetrievalConfig(top_k_lexical=8, top_k_dense=8, top_k_reranked=4))
    manager = ProviderManager([], config)
    pipeline = ExamRAGPipeline(config, manager)

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    assert summary["question_count"] == 2
    assert (exam_dir / "answers.csv").exists()
    run_dir = exam_dir / ".exam_rag" / "runs" / Path(summary["run_dir"]).name
    assert (run_dir / "answers.jsonl").exists()
    assert (run_dir / "review.csv").exists()

    answers = []
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            answers.append(json.loads(line))
    assert answers[0]["final_answer"] == "Paris"
    assert "retrieval" in answers[1]["final_answer"].lower()
    assert summary["retrieval_preset"] == "balanced"
    assert summary["reranker_strategy"] == "heuristic"
    assert summary["max_concurrent_questions"] == 4
    assert summary["answer_mode"] == "grounded"
    assert summary["elapsed_seconds"] >= 0.0
    assert "started_at" in summary
    assert "completed_at" in summary


def test_answer_writes_json_submission_with_option_labels(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "chapter1.txt").write_text("Paris is the capital of France.", encoding="utf-8")

    questions_path = exam_dir / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "question": "Which city is the capital of France?",
                    "A": "Berlin",
                    "B": "Paris",
                    "C": "Madrid",
                    "D": "Rome",
                    "answer": "",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    config = AppConfig(retrieval=RetrievalConfig(top_k_lexical=8, top_k_dense=8, top_k_reranked=4))
    manager = ProviderManager([], config)
    pipeline = ExamRAGPipeline(config, manager)

    out_path = exam_dir / "submission.json"
    summary = pipeline.answer(exam_dir, questions_path, out_path)

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["output_path"] == str(out_path)
    assert payload == [{"question_id": "1", "answer": "B"}]


def test_different_chunking_strategies_use_isolated_index_directories(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text(
        "Heading:\n\nParis is the capital of France. It is known for the Eiffel Tower.",
        encoding="utf-8",
    )

    word_config = AppConfig(chunking=ChunkingConfig(strategy="word_window", max_chunk_words=6, overlap_words=2))
    hierarchical_config = AppConfig(chunking=ChunkingConfig(strategy="hierarchical", max_chunk_words=6, overlap_words=2))

    word_pipeline = ExamRAGPipeline(word_config, ProviderManager([], word_config))
    hierarchical_pipeline = ExamRAGPipeline(hierarchical_config, ProviderManager([], hierarchical_config))

    word_summary = word_pipeline.ingest(exam_dir)
    hierarchical_summary = hierarchical_pipeline.ingest(exam_dir)

    assert word_summary["chunking_strategy"] == "word_window"
    assert hierarchical_summary["chunking_strategy"] == "hierarchical"
    assert word_summary["index_dir"] != hierarchical_summary["index_dir"]

    word_manifest = CorpusStore(exam_dir, word_config).load_index().manifest
    hierarchical_manifest = CorpusStore(exam_dir, hierarchical_config).load_index().manifest
    assert word_manifest["chunking_strategy"] == "word_window"
    assert hierarchical_manifest["chunking_strategy"] == "hierarchical"


def test_benchmark_writes_comparison_table(tmp_path, monkeypatch):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    questions_path = exam_dir / "questions.txt"
    questions_path.write_text("Q1 What is the capital of France?", encoding="utf-8")

    monkeypatch.setenv("RAG_BENCHMARK_CHUNKING_STRATEGIES", "word_window")
    monkeypatch.setenv("RAG_BENCHMARK_RETRIEVAL_PRESETS", "fast,balanced")
    monkeypatch.setenv("RAG_BENCHMARK_RERANKERS", "heuristic")

    config = AppConfig(chunking=ChunkingConfig(strategy="word_window"), retrieval=RetrievalConfig())
    manager = ProviderManager([], config)
    pipeline = ExamRAGPipeline(config, manager)

    summary = pipeline.benchmark(exam_dir, questions_path, exam_dir / "bench")

    assert summary["benchmark_count"] == 2
    assert (exam_dir / "bench" / "benchmark_summary.csv").exists()
    assert summary["elapsed_seconds"] >= 0.0


def test_extractive_candidates_skip_heading_only_sentences():
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="## What is Machine Learning?",
            source_path="a.txt",
            location="paragraph:1",
            fused_score=0.1,
            rerank_score=0.95,
        ),
        RetrievedEvidence(
            chunk_id="2",
            text="Machine learning is a subset of AI that learns from data.",
            source_path="a.txt",
            location="paragraph:2",
            fused_score=0.1,
            rerank_score=0.8,
        ),
    ]
    candidates = _extractive_candidates("What is machine learning?", evidence)
    assert candidates
    assert candidates[0].startswith("Machine learning is a subset of AI")


def test_extractive_candidates_prefer_definition_pattern_over_contrastive_sentence():
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="Unlike supervised learning, there is no labeled dataset; the agent receives feedback through rewards and penalties.",
            source_path="a.txt",
            location="paragraph:1",
            fused_score=0.1,
            rerank_score=0.9,
        ),
        RetrievedEvidence(
            chunk_id="2",
            text="Supervised learning involves training a model on a labeled dataset.",
            source_path="a.txt",
            location="paragraph:2",
            fused_score=0.1,
            rerank_score=0.7,
        ),
    ]
    candidates = _extractive_candidates("What is supervised learning?", evidence)
    assert candidates
    assert candidates[0].startswith("Supervised learning involves training")


class _NamedProvider:
    def __init__(self, name: str, delay: float = 0.0, fail_answers: bool = False):
        self.name = name
        self.delay = delay
        self.fail_answers = fail_answers

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def answer_mcq(self, question, options, evidence, language, mode="grounded"):
        if self.fail_answers:
            raise RuntimeError(f"{self.name} down")
        time.sleep(self.delay)
        return ProviderResponse(text=options[0], provider_name=self.name, confidence=0.8)

    def answer_mcq_batch(self, batch_items, language, mode="grounded"):
        if self.fail_answers:
            raise RuntimeError(f"{self.name} down")
        time.sleep(self.delay)
        answers = []
        for item in batch_items:
            answers.append(
                {
                    "question_id": item["question_id"],
                    "answer_label": "A",
                    "answer_text": item["options"][0],
                    "confidence": 0.81,
                }
            )
        return ProviderResponse(text="batch", provider_name=self.name, confidence=0.81, metadata={"answers": answers})

    def answer_short(self, question, evidence, language, mode="grounded"):
        if self.fail_answers:
            raise RuntimeError(f"{self.name} down")
        time.sleep(self.delay)
        return ProviderResponse(text=f"{self.name}:{question}", provider_name=self.name, confidence=0.8)

    def answer_long(self, question, evidence, language, mode="grounded"):
        if self.fail_answers:
            raise RuntimeError(f"{self.name} down")
        time.sleep(self.delay)
        return ProviderResponse(text=f"{self.name}:{question}", provider_name=self.name, confidence=0.8)

    def verify(self, question, answer, evidence, language):
        return ProviderResponse(text="supported", provider_name=self.name, confidence=0.9)

    def rerank(self, query, candidates, language):
        return [0.5 for _ in candidates]

    def health_check(self):
        return {"provider": self.name, "provider_type": "test", "base_url": None, "chat_model": "stub", "embedding_model": None, "chat_ok": True, "embedding_ok": None, "ok": True, "errors": []}


class _CountingProvider(_NamedProvider):
    def __init__(self, name: str, delay: float = 0.0, fail_answers: bool = False):
        super().__init__(name, delay=delay, fail_answers=fail_answers)
        self.answer_calls = 0
        self.verify_calls = 0
        self.batch_calls = 0

    def answer_mcq(self, question, options, evidence, language, mode="grounded"):
        self.answer_calls += 1
        return super().answer_mcq(question, options, evidence, language, mode=mode)

    def answer_mcq_batch(self, batch_items, language, mode="grounded"):
        self.batch_calls += 1
        return super().answer_mcq_batch(batch_items, language, mode=mode)

    def answer_short(self, question, evidence, language, mode="grounded"):
        self.answer_calls += 1
        return super().answer_short(question, evidence, language, mode=mode)

    def answer_long(self, question, evidence, language, mode="grounded"):
        self.answer_calls += 1
        return super().answer_long(question, evidence, language, mode=mode)

    def verify(self, question, answer, evidence, language):
        self.verify_calls += 1
        return super().verify(question, answer, evidence, language)


def test_answer_round_robin_dispatch_preserves_output_order(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text("Alpha. Beta. Gamma. Delta.", encoding="utf-8")
    questions_path = exam_dir / "questions.csv"
    with questions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question"])
        writer.writeheader()
        for idx in range(1, 5):
            writer.writerow({"question_id": str(idx), "question": f"Question {idx}?"})

    config = AppConfig(
        providers=[
            ProviderConfig(name="p1", max_concurrency=1),
            ProviderConfig(name="p2", max_concurrency=1),
            ProviderConfig(name="p3", max_concurrency=1),
        ],
        retrieval=RetrievalConfig(top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
    )
    manager = ProviderManager(
        [
            _NamedProvider("p1", delay=0.15),
            _NamedProvider("p2", delay=0.01),
            _NamedProvider("p3", delay=0.05),
        ],
        config,
    )
    pipeline = ExamRAGPipeline(config, manager)

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answers = [json.loads(line) for line in handle]
    assert [row["question_id"] for row in answers] == ["1", "2", "3", "4"]
    assert [row["metadata"]["assigned_provider"] for row in answers] == ["p1", "p2", "p3", "p1"]
    assert [row["provider_used"] for row in answers] == ["p1", "p2", "p3", "p1"]
    assert summary["provider_dispatch_strategy"] == "round_robin"
    assert summary["provider_concurrency"] == {"p1": 1, "p2": 1, "p3": 1}


def test_answer_falls_back_from_assigned_provider_and_records_metadata(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    questions_path = exam_dir / "questions.txt"
    questions_path.write_text("Q1 What is the capital of France?", encoding="utf-8")

    config = AppConfig(
        providers=[
            ProviderConfig(name="p1", max_concurrency=1),
            ProviderConfig(name="p2", max_concurrency=1),
        ],
        retrieval=RetrievalConfig(top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
        easy_question_policy="provider",
    )
    manager = ProviderManager([_NamedProvider("p1", fail_answers=True), _NamedProvider("p2")], config)
    pipeline = ExamRAGPipeline(config, manager)

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answer = json.loads(next(handle))
    assert answer["metadata"]["assigned_provider"] == "p1"
    assert answer["provider_used"] == "p2"
    assert answer["metadata"]["fallback_count"] == 1
    assert answer["metadata"]["fallback_path"] == ["p1"]


def test_easy_question_uses_direct_extractive_and_skips_verification(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    questions_path = exam_dir / "questions.txt"
    questions_path.write_text("Q1 What is the capital of France?", encoding="utf-8")

    provider = _CountingProvider("p1")
    config = AppConfig(
        providers=[ProviderConfig(name="p1", max_concurrency=1)],
        retrieval=RetrievalConfig(query_retrieval_mode="adaptive", top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
        verification_policy="hard_only",
        easy_question_policy="extractive_first",
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider], config))

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answer = json.loads(next(handle))
    assert answer["provider_used"] == "extractive"
    assert answer["metadata"]["question_difficulty"] == "easy"
    assert answer["metadata"]["query_retrieval_mode_used"] == "local_fast"
    assert answer["metadata"]["verification_skipped"] is True
    assert answer["metadata"]["answer_policy_used"] == "direct_extractive"
    assert provider.answer_calls == 0
    assert provider.verify_calls == 0
    assert summary["verification_skipped_count"] == 1
    assert summary["easy_count"] == 1


def test_hard_question_uses_provider_answer_and_verify(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text(
        "RAG combines retrieval with generation. It uses external documents to improve answers.",
        encoding="utf-8",
    )
    questions_path = exam_dir / "questions.txt"
    questions_path.write_text("Q1 Explain how retrieval-augmented generation works and why it improves answers.", encoding="utf-8")

    provider = _CountingProvider("p1")
    config = AppConfig(
        providers=[ProviderConfig(name="p1", max_concurrency=1)],
        retrieval=RetrievalConfig(query_retrieval_mode="adaptive", top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
        verification_policy="hard_only",
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider], config))

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answer = json.loads(next(handle))
    assert answer["provider_used"] == "p1"
    assert answer["metadata"]["question_difficulty"] == "hard"
    assert answer["metadata"]["verification_skipped"] is False
    assert answer["metadata"]["answer_policy_used"] == "provider_answer_with_verify"
    assert provider.answer_calls == 1
    assert provider.verify_calls == 1
    assert summary["hard_count"] == 1
    assert summary["verification_count"] == 1


def test_fast_mcq_mode_uses_local_score_without_provider(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    questions_path = exam_dir / "questions.csv"
    with questions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question", "option_a", "option_b", "option_c"])
        writer.writeheader()
        writer.writerow({"question_id": "1", "question": "Which city is the capital of France?", "option_a": "Paris", "option_b": "Berlin", "option_c": "Rome"})

    provider = _CountingProvider("p1")
    config = AppConfig(
        providers=[ProviderConfig(name="p1", max_concurrency=1)],
        retrieval=RetrievalConfig(top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
        fast_mcq_mode=True,
        mcq_verification_policy="never",
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider], config))

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answer = json.loads(next(handle))
    assert answer["provider_used"] == "mcq_fast_path"
    assert answer["final_answer"] == "Paris"
    assert answer["metadata"]["mcq_fast_mode"] is True
    assert answer["metadata"]["mcq_answer_source"] == "local_score"
    assert answer["metadata"]["verification_skipped"] is True
    assert provider.answer_calls == 0
    assert provider.batch_calls == 0
    assert provider.verify_calls == 0


def test_fast_mcq_mode_batches_ambiguous_questions_and_can_output_labels(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text(
        "France has Paris as its capital. Germany has Berlin as its capital.",
        encoding="utf-8",
    )
    questions_path = exam_dir / "questions.csv"
    with questions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question", "option_a", "option_b"])
        writer.writeheader()
        writer.writerow({"question_id": "1", "question": "Choose the capital city of France.", "option_a": "Paris", "option_b": "Berlin"})
        writer.writerow({"question_id": "2", "question": "Choose the capital city of Germany.", "option_a": "Paris", "option_b": "Berlin"})

    provider = _CountingProvider("p1")
    config = AppConfig(
        providers=[ProviderConfig(name="p1", max_concurrency=1)],
        retrieval=RetrievalConfig(top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
        fast_mcq_mode=True,
        mcq_batch_size=8,
        mcq_local_accept_threshold=0.95,
        mcq_margin_threshold=0.5,
        mcq_output_format="label",
        mcq_verification_policy="never",
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider], config))

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answers = [json.loads(line) for line in handle]
    assert answers[0]["final_answer"] == "A"
    assert answers[1]["final_answer"] == "A"
    assert answers[0]["metadata"]["mcq_answer_source"] == "batch_provider"
    assert answers[0]["metadata"]["output_format_used"] == "label"
    assert answers[0]["metadata"]["selected_text"] == "Paris"
    assert answers[0]["metadata"]["selected_label"] == "A"
    assert answers[0]["metadata"]["batched_with_count"] == 2
    assert provider.batch_calls == 1
    assert summary["mcq_fast_count"] == 2
    assert summary["mcq_batch_count"] == 2
    assert summary["mcq_batch_request_count"] == 1
    assert summary["average_mcq_batch_size"] == 2.0


def test_mcq_speed_mode_v2_pins_batches_to_primary_provider_and_reports_metrics(tmp_path):
    exam_dir = tmp_path / "exam"
    exam_dir.mkdir()
    (exam_dir / "doc.txt").write_text(
        "France has Paris as its capital. Germany has Berlin as its capital. Spain has Madrid as its capital.",
        encoding="utf-8",
    )
    questions_path = exam_dir / "questions.csv"
    with questions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "question", "option_a", "option_b"])
        writer.writeheader()
        writer.writerow({"question_id": "1", "question": "Choose the capital city of France.", "option_a": "Paris", "option_b": "Berlin"})
        writer.writerow({"question_id": "2", "question": "Choose the capital city of Germany.", "option_a": "Paris", "option_b": "Berlin"})
        writer.writerow({"question_id": "3", "question": "Choose the capital city of Spain.", "option_a": "Madrid", "option_b": "Berlin"})

    provider_1 = _CountingProvider("p1")
    provider_2 = _CountingProvider("p2")
    config = AppConfig(
        providers=[
            ProviderConfig(name="p1", max_concurrency=1),
            ProviderConfig(name="p2", max_concurrency=1),
        ],
        retrieval=RetrievalConfig(top_k_lexical=4, top_k_dense=0, top_k_reranked=2),
        fast_mcq_mode=True,
        mcq_batch_size=10,
        mcq_local_accept_threshold=0.95,
        mcq_margin_threshold=0.5,
        mcq_verification_policy="never",
        mcq_speed_mode_v2=True,
        mcq_primary_provider="p2",
        mcq_fallback_providers=["p1"],
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider_1, provider_2], config))

    summary = pipeline.answer(exam_dir, questions_path, exam_dir / "answers.csv")

    run_dir = Path(summary["run_dir"])
    with (run_dir / "answers.jsonl").open("r", encoding="utf-8") as handle:
        answers = [json.loads(line) for line in handle]
    assert provider_1.batch_calls == 0
    assert provider_2.batch_calls == 1
    assert all(answer["metadata"]["mcq_speed_mode_v2"] is True for answer in answers)
    assert all(answer["metadata"]["mcq_provider_primary"] == "p2" for answer in answers)
    assert summary["mcq_batch_request_count"] == 1
    assert summary["mcq_batched_question_count"] == 3
    assert summary["provider_fallback_count"] == 0
    assert "batch_answer_seconds" in summary["timing"]


def test_hard_questions_can_prefer_non_dispatch_provider(tmp_path):
    fast_provider = _CountingProvider("grok_fast")
    hard_provider = _CountingProvider("grok_hard")
    config = AppConfig(
        providers=[
            ProviderConfig(name="grok_fast", max_concurrency=1, dispatch_enabled=True),
            ProviderConfig(name="grok_hard", max_concurrency=1, dispatch_enabled=False),
        ],
        retrieval=RetrievalConfig(top_k_lexical=4, top_k_dense=0, top_k_reranked=2, query_retrieval_mode="hybrid"),
        easy_question_policy="provider",
        verification_policy="never",
        easy_preferred_providers=["grok_fast"],
        hard_preferred_providers=["grok_hard", "grok_fast"],
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([fast_provider, hard_provider], config))
    question = QuestionItem(
        question_id="1",
        raw_text="Explain how the bias variance tradeoff works and why it matters.",
        detected_language="en",
        detected_type="long_answer",
    )
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="The goal is to find the sweet spot that minimizes total error by balancing bias and variance.",
            source_path="doc.txt",
            location="paragraph:1",
            fused_score=0.2,
            rerank_score=0.9,
        )
    ]
    answer = pipeline._answer_one(
        question,
        evidence,
        embedding_strategy="provider:grok_fast",
        assigned_provider="grok_fast",
        fallback_chain=["grok_fast"],
        question_index=0,
        question_difficulty="hard",
        retrieval_mode_used="hybrid",
    )

    assert hard_provider.answer_calls >= 1
    assert answer.provider_used == "grok_hard"


def test_definition_extractor_reads_metric_definition_from_colon_block():
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="### Classification Metrics - Accuracy: Proportion of correctly classified instances - AUC-ROC: Area under the Receiver Operating Characteristics curve - Confusion Matrix: Table showing true positives and false positives",
            source_path="a.txt",
            location="paragraph:1",
            fused_score=0.1,
            rerank_score=0.95,
        )
    ]
    extracted = _extract_definition_or_list_answer("What is AUC-ROC?", evidence)
    assert extracted is not None
    assert extracted["text"] == "Area under the Receiver Operating Characteristics curve"


def test_definition_extractor_reads_confusion_matrix_from_colon_block():
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="### Classification Metrics - Accuracy: Proportion of correctly classified instances - AUC-ROC: Area under the Receiver Operating Characteristics curve - Confusion Matrix: Table showing true positives, true negatives, false positives, false negatives",
            source_path="a.txt",
            location="paragraph:1",
            fused_score=0.1,
            rerank_score=0.95,
        )
    ]
    extracted = _extract_definition_or_list_answer("What is a confusion matrix?", evidence)
    assert extracted is not None
    assert extracted["text"].startswith("Table showing true positives")


def test_definition_extractor_reads_learning_types_from_expanded_evidence():
    evidence = [
        RetrievedEvidence(
            chunk_id="h",
            text="## Types of Machine Learning",
            source_path="a.txt",
            location="paragraph:4",
            fused_score=0.1,
            rerank_score=0.95,
        ),
        RetrievedEvidence(
            chunk_id="s1",
            text="### Supervised Learning Supervised learning involves training a model on a labeled dataset.",
            source_path="a.txt",
            location="paragraph:5",
            fused_score=0.1,
            rerank_score=0.9,
        ),
        RetrievedEvidence(
            chunk_id="s2",
            text="### Unsupervised Learning Unsupervised learning deals with unlabeled data.",
            source_path="a.txt",
            location="paragraph:6",
            fused_score=0.1,
            rerank_score=0.88,
        ),
        RetrievedEvidence(
            chunk_id="s3",
            text="### Semi-Supervised Learning Semi-supervised learning uses a small amount of labeled data.",
            source_path="a.txt",
            location="paragraph:7",
            fused_score=0.1,
            rerank_score=0.87,
        ),
        RetrievedEvidence(
            chunk_id="s4",
            text="### Reinforcement Learning Reinforcement learning learns by rewards and penalties.",
            source_path="a.txt",
            location="paragraph:8",
            fused_score=0.1,
            rerank_score=0.86,
        ),
    ]
    extracted = _extract_definition_or_list_answer("What are the main types of machine learning?", evidence)
    assert extracted is not None
    assert extracted["text"] == "Supervised Learning, Unsupervised Learning, Semi-Supervised Learning, Reinforcement Learning"


def test_term_query_merge_boosts_exact_subject_match():
    primary = [
        RetrievedEvidence(
            chunk_id="1",
            text="General machine learning introduction.",
            source_path="a.txt",
            location="paragraph:1",
            fused_score=0.1,
            rerank_score=0.6,
        )
    ]
    extra = [
        RetrievedEvidence(
            chunk_id="2",
            text="Dropout randomly disables neurons during training to reduce overfitting.",
            source_path="b.txt",
            location="paragraph:2",
            fused_score=0.1,
            rerank_score=0.55,
        )
    ]
    merged = _merge_term_query_results("What is dropout in neural networks?", primary, extra)
    assert merged[0].chunk_id == "2"


def test_legal_topic_boost_prefers_matching_record_title():
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="Quy định chung về xử phạt vi phạm hành chính.",
            source_path="law.json",
            location="record:R1#paragraph:1",
            fused_score=0.1,
            rerank_score=0.60,
            metadata={"record_id": "R1", "record_title": "Điều 1. Quy định chung", "demuc_name": "Xử phạt", "chude_name": "Hành chính"},
        ),
        RetrievedEvidence(
            chunk_id="2",
            text="Người điều khiển xe mô tô phải đội mũ bảo hiểm theo quy định.",
            source_path="law.json",
            location="record:R2#paragraph:1",
            fused_score=0.1,
            rerank_score=0.56,
            metadata={"record_id": "R2", "record_title": "Điều 8. Mũ bảo hiểm", "demuc_name": "Giao thông", "chude_name": "Đường bộ"},
        ),
    ]

    boosted, changed = _apply_legal_topic_boost("Theo quy định, mũ bảo hiểm áp dụng với người điều khiển xe mô tô như thế nào?", evidence)

    assert changed is True
    assert boosted[0].chunk_id == "2"


def test_hard_question_uses_hard_question_answer_mode():
    provider = _CountingProvider("p1")
    config = AppConfig(
        providers=[ProviderConfig(name="p1", max_concurrency=1)],
        answer_mode="grounded",
        hard_question_answer_mode="freeform",
        verification_policy="never",
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider], config))
    question = QuestionItem(
        question_id="1",
        raw_text="Explain why retrieval-augmented generation improves answer quality.",
        detected_language="en",
        detected_type="long_answer",
    )
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="RAG combines retrieval with generation and uses external documents to improve answer grounding.",
            source_path="doc.txt",
            location="paragraph:1",
            fused_score=0.2,
            rerank_score=0.9,
        )
    ]
    answer = pipeline._answer_one(
        question,
        evidence,
        embedding_strategy="provider:p1",
        assigned_provider="p1",
        fallback_chain=["p1"],
        question_index=0,
        question_difficulty="hard",
        retrieval_mode_used="hybrid",
    )
    assert answer.metadata["answer_mode"] == "freeform"


def test_generic_definition_chunk_forces_provider_instead_of_direct_extractive():
    provider = _CountingProvider("p1")
    config = AppConfig(
        providers=[ProviderConfig(name="p1", max_concurrency=1)],
        easy_question_policy="extractive_first",
        verification_policy="never",
        extractive_require_subject_match=True,
        generic_chunk_penalty=True,
        force_provider_for_weak_definitions=True,
    )
    pipeline = ExamRAGPipeline(config, ProviderManager([provider], config))
    question = QuestionItem(
        question_id="1",
        raw_text="What is dropout?",
        detected_language="en",
        detected_type="short_answer",
    )
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="Interpretability Research Understand what's happening inside neural networks.",
            source_path="doc.txt",
            location="paragraph:1",
            fused_score=0.2,
            rerank_score=0.82,
        ),
        RetrievedEvidence(
            chunk_id="2",
            text="Techniques to prevent overfitting include dropout for neural networks.",
            source_path="doc.txt",
            location="paragraph:2",
            fused_score=0.2,
            rerank_score=0.8,
        ),
    ]
    postprocessed, meta = pipeline._postprocess_evidence(question, evidence, type("R", (), {"artifacts": type("A", (), {"chunks": []})()})())
    answer = pipeline._answer_one(
        question,
        postprocessed,
        embedding_strategy="provider:p1",
        assigned_provider="p1",
        fallback_chain=["p1"],
        question_index=0,
        question_difficulty="easy",
        retrieval_mode_used="adaptive",
        evidence_meta=meta,
    )

    assert answer.provider_used == "p1"
    assert answer.metadata["forced_provider_for_definition"] is True
    assert answer.metadata["generic_chunk_penalty_applied"] is True
    assert provider.answer_calls >= 1


def test_definition_question_with_weak_subject_match_is_classified_hard():
    config = AppConfig()
    pipeline = ExamRAGPipeline(config, ProviderManager([], config))
    question = QuestionItem(
        question_id="1",
        raw_text="What is dropout?",
        detected_language="en",
        detected_type="short_answer",
    )
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            text="Interpretability Research Understand what's happening inside neural networks.",
            source_path="doc.txt",
            location="paragraph:1",
            fused_score=0.2,
            rerank_score=0.9,
        ),
        RetrievedEvidence(
            chunk_id="2",
            text="Artificial neural networks are inspired by the brain.",
            source_path="doc.txt",
            location="paragraph:2",
            fused_score=0.2,
            rerank_score=0.88,
        ),
    ]

    assert pipeline._classify_question_difficulty(question, evidence) == "hard"
