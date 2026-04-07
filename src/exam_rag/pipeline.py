from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
import threading

from .chunking import chunk_sections
from .config import AppConfig
from .parsers import build_doc_id, parse_exam_documents
from .providers import ProviderManager, ProviderResponse
from .questions import load_questions
from .retrieval import CorpusStore, HybridRetriever, build_manifest
from .types import AnswerResult, DocumentChunk, QuestionItem, RetrievedEvidence
from .utils import clamp, ensure_dir, monotonic_seconds, normalize_whitespace, stable_id, strip_markup, utc_now_iso, write_json, write_jsonl


@dataclass(slots=True)
class AssignedQuestion:
    index: int
    question: QuestionItem
    assigned_provider: str | None
    fallback_chain: list[str]


@dataclass(slots=True)
class MCQBatchItem:
    assignment: AssignedQuestion
    evidence: list[RetrievedEvidence]
    question_difficulty: str
    retrieval_mode_used: str


class ExamRAGPipeline:
    def __init__(self, config: AppConfig, provider_manager: ProviderManager) -> None:
        self.config = config
        self.provider_manager = provider_manager
        self._query_embedding_cache: dict[str, list[float]] = {}
        self._query_embedding_lock = threading.Lock()
        self._verify_semaphore = threading.BoundedSemaphore(max(1, self.config.verify_max_concurrency))
        self._stats_lock = threading.Lock()
        self._knowledge_fallback_lock = threading.Lock()
        self._knowledge_fallback_budget = 0
        self._knowledge_fallback_used = 0
        self._artifact_cache_key: int | None = None
        self._chunk_by_id: dict[str, DocumentChunk] = {}
        self._chunks_by_record_id: dict[str, list[DocumentChunk]] = {}
        self._stats = self._new_stats()

    def _new_stats(self) -> dict[str, float | int]:
        return {
            "mcq_batch_request_count": 0,
            "mcq_batch_split_count": 0,
            "mcq_single_fallback_count": 0,
            "mcq_local_answer_count": 0,
            "mcq_hybrid_retrieval_count": 0,
            "mcq_local_retrieval_count": 0,
            "provider_fallback_count": 0,
            "knowledge_fallback_count": 0,
            "mcq_total_batched_question_count": 0,
            "timing_retrieval_seconds": 0.0,
            "timing_batch_answer_seconds": 0.0,
            "timing_verify_seconds": 0.0,
            "timing_fallback_seconds": 0.0,
            "definition_rule_extract_count": 0,
            "missing_evidence_guard_count": 0,
            "context_expansion_count": 0,
            "context_expansion_helped_count": 0,
            "extractive_rejected_subject_mismatch_count": 0,
            "generic_chunk_penalty_count": 0,
            "forced_provider_for_definition_count": 0,
            "legal_topic_boost_count": 0,
            "legal_context_expansion_count": 0,
        }

    def _reset_stats(self) -> None:
        with self._stats_lock:
            self._stats = self._new_stats()
        with self._knowledge_fallback_lock:
            self._knowledge_fallback_budget = 0
            self._knowledge_fallback_used = 0

    def _add_stat(self, key: str, value: float | int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + value

    def _stats_snapshot(self) -> dict[str, float | int]:
        with self._stats_lock:
            return dict(self._stats)

    def _configure_knowledge_fallback_budget(self, question_count: int) -> None:
        ratio = max(0.0, self.config.knowledge_fallback_budget_ratio)
        budget = math.ceil(question_count * ratio) if ratio > 0 else 0
        with self._knowledge_fallback_lock:
            self._knowledge_fallback_budget = budget
            self._knowledge_fallback_used = 0

    def _reserve_knowledge_fallback(self, severity_score: float) -> bool:
        if severity_score < self.config.knowledge_fallback_min_score:
            return False
        with self._knowledge_fallback_lock:
            if self._knowledge_fallback_used >= self._knowledge_fallback_budget:
                return False
            self._knowledge_fallback_used += 1
            return True

    def ingest(self, exam_dir: Path, ignore_paths: set[Path] | None = None) -> dict:
        started_at = utc_now_iso()
        started_timer = monotonic_seconds()
        store = CorpusStore(exam_dir, self.config)
        sections, warnings = parse_exam_documents(exam_dir, ignore_paths=ignore_paths, config=self.config)
        chunks: list[DocumentChunk] = []
        for section in chunk_sections(sections, self.config.chunking):
            doc_id = build_doc_id(section.source_path)
            chunk_id = stable_id(doc_id, section.location, section.text[:80], self.config.chunking.strategy)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_path=section.source_path,
                    location=section.location,
                    text=section.text,
                    metadata=dict(section.metadata or {}),
                )
            )
        embedding_strategy = self.provider_manager.select_embedding_strategy()
        embeddings = self.provider_manager.embed([chunk.text for chunk in chunks], strategy=embedding_strategy) if chunks else []
        manifest = build_manifest(
            chunks,
            embedding_strategy=embedding_strategy,
            chunking_config={
                "strategy": self.config.chunking.strategy,
                "max_chunk_words": self.config.chunking.max_chunk_words,
                "min_chunk_words": self.config.chunking.min_chunk_words,
                "overlap_words": self.config.chunking.overlap_words,
                "sentence_overlap": self.config.chunking.sentence_overlap,
                "pdf_parser_backend": self.config.pdf_parser_backend,
                "pdf_parser_fallback": self.config.pdf_parser_fallback,
                "docx_parse_tables": self.config.docx_parse_tables,
                "docx_parse_headings": self.config.docx_parse_headings,
                "docx_parse_lists": self.config.docx_parse_lists,
            },
            warnings=warnings,
        )
        store.save_index(chunks, embeddings, manifest)
        return {
            "started_at": started_at,
            "completed_at": utc_now_iso(),
            "elapsed_seconds": round(monotonic_seconds() - started_timer, 3),
            "chunk_count": len(chunks),
            "warning_count": len(warnings),
            "embedding_strategy": embedding_strategy,
            "chunking_strategy": self.config.chunking.strategy,
            "index_dir": str(store.index_dir),
            "warnings": warnings,
        }

    def ensure_index(self, exam_dir: Path, question_path: Path | None = None) -> None:
        store = CorpusStore(exam_dir, self.config)
        if store.has_index():
            return
        ignore_paths = set()
        if question_path and question_path.is_relative_to(exam_dir):
            ignore_paths.add(question_path.resolve())
        self.ingest(exam_dir, ignore_paths=ignore_paths)

    def answer(self, exam_dir: Path, question_path: Path, out_path: Path) -> dict:
        started_at = utc_now_iso()
        started_timer = monotonic_seconds()
        self._reset_stats()
        self.ensure_index(exam_dir, question_path=question_path)
        store = CorpusStore(exam_dir, self.config)
        artifacts = store.load_index()
        retriever = HybridRetriever(artifacts, self.config, provider_manager=self.provider_manager)
        questions = load_questions(question_path)
        self._configure_knowledge_fallback_budget(len(questions))
        results: list[AnswerResult | None] = [None] * len(questions)
        embedding_strategy = artifacts.manifest.get("embedding_strategy", f"local-ngram:{self.config.retrieval.embedding_dimension}")
        assignments = self._assign_questions(questions)
        dispatchable_names = self.provider_manager.get_dispatchable_provider_names()
        mcq_assignments = [assignment for assignment in assignments if self.config.fast_mcq_mode and assignment.question.detected_type == "multiple_choice" and assignment.question.options]
        standard_assignments = [assignment for assignment in assignments if assignment not in mcq_assignments]

        if not assignments:
            finalized_results: list[AnswerResult] = []
        else:
            if standard_assignments:
                self._process_standard_assignments(standard_assignments, results, retriever, embedding_strategy, dispatchable_names)
            if mcq_assignments:
                self._process_fast_mcq_assignments(mcq_assignments, results, retriever, embedding_strategy, dispatchable_names)
            finalized_results = [result for result in results if result is not None]

        run_dir = store.create_run_dir()
        self._write_run(run_dir, finalized_results, questions, out_path)
        summary = self._build_summary(run_dir, finalized_results, questions, out_path)
        summary["started_at"] = started_at
        summary["completed_at"] = utc_now_iso()
        summary["elapsed_seconds"] = round(monotonic_seconds() - started_timer, 3)
        write_json(run_dir / "summary.json", summary)
        return summary

    def _process_standard_assignments(
        self,
        assignments: list[AssignedQuestion],
        results: list[AnswerResult | None],
        retriever: HybridRetriever,
        embedding_strategy: str,
        dispatchable_names: list[str],
    ) -> None:
        if not assignments:
            return
        if not dispatchable_names:
            max_workers = max(1, min(self.config.max_concurrent_questions, len(assignments)))
            if max_workers == 1:
                for assignment in assignments:
                    results[assignment.index] = self._answer_assigned_question(assignment, retriever, embedding_strategy)
                return
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(self._answer_assigned_question, assignment, retriever, embedding_strategy): assignment.index
                    for assignment in assignments
                }
                for future in as_completed(future_to_index):
                    results[future_to_index[future]] = future.result()
            return
        provider_limits = self.provider_manager.get_provider_concurrency_limits()
        executors = {
            provider_name: ThreadPoolExecutor(max_workers=max(1, provider_limits.get(provider_name, 1)))
            for provider_name in dispatchable_names
        }
        future_to_index = {}
        try:
            for assignment in assignments:
                target_provider = assignment.assigned_provider or dispatchable_names[0]
                future = executors[target_provider].submit(self._answer_assigned_question, assignment, retriever, embedding_strategy)
                future_to_index[future] = assignment.index
            for future in as_completed(future_to_index):
                results[future_to_index[future]] = future.result()
        finally:
            for executor in executors.values():
                executor.shutdown(wait=True)

    def _process_fast_mcq_assignments(
        self,
        assignments: list[AssignedQuestion],
        results: list[AnswerResult | None],
        retriever: HybridRetriever,
        embedding_strategy: str,
        dispatchable_names: list[str],
    ) -> None:
        grouped: dict[tuple[str, str], list[AssignedQuestion]] = {}
        provider_fallback = dispatchable_names[0] if dispatchable_names else None
        for assignment in assignments:
            preferred_chain = self._mcq_preferred_chain(assignment)
            provider_name = preferred_chain[0] if preferred_chain else assignment.assigned_provider or provider_fallback or "heuristic"
            key = (provider_name, assignment.question.detected_language)
            grouped.setdefault(key, []).append(assignment)
        provider_limits = self.provider_manager.get_provider_concurrency_limits()
        executors = {
            provider_name: ThreadPoolExecutor(max_workers=max(1, provider_limits.get(provider_name, 1)))
            for provider_name, _ in grouped.keys()
        } or {"heuristic": ThreadPoolExecutor(max_workers=1)}
        future_to_key = {}
        try:
            for (provider_name, language), provider_assignments in grouped.items():
                chunks = [provider_assignments[index : index + max(1, self.config.mcq_batch_size)] for index in range(0, len(provider_assignments), max(1, self.config.mcq_batch_size))]
                for batch_index, batch_assignments in enumerate(chunks):
                    future = executors[provider_name].submit(
                        self._process_single_mcq_batch,
                        batch_assignments,
                        retriever,
                        embedding_strategy,
                        batch_index,
                        language,
                    )
                    future_to_key[future] = (provider_name, batch_assignments)
            for future in as_completed(future_to_key):
                batch_results = future.result()
                for result in batch_results:
                    question_index = int(result.metadata.get("question_index", -1))
                    if question_index >= 0:
                        results[question_index] = result
        finally:
            for executor in executors.values():
                executor.shutdown(wait=True)

    def _process_single_mcq_batch(
        self,
        assignments: list[AssignedQuestion],
        retriever: HybridRetriever,
        embedding_strategy: str,
        batch_index: int,
        language: str,
    ) -> list[AnswerResult]:
        batch_items = self._retrieve_mcq_batch_items(assignments, retriever, embedding_strategy)
        local_results: list[AnswerResult] = []
        provider_batch_items: list[MCQBatchItem] = []
        for item in batch_items:
            local_choice, local_margin, local_score = _select_fast_mcq_option_with_metrics(
                item.assignment.question.raw_text,
                item.assignment.question.options or [],
                item.evidence,
                accept_threshold=self.config.mcq_local_accept_threshold,
                margin_threshold=self.config.mcq_margin_threshold,
            )
            if local_choice is not None and self.config.mcq_fast_policy in {"lexical_first", "batch_provider", "hybrid_gate"}:
                local_results.append(
                    self._build_mcq_answer_result(
                        item,
                        selected_text=local_choice,
                        provider_name="mcq_fast_path",
                        confidence=max(0.65, local_score),
                        mcq_answer_source="local_score",
                        batch_index=batch_index,
                        batched_with_count=len(assignments),
                        local_margin=local_margin,
                    )
                )
            else:
                provider_batch_items.append(item)
        provider_results = self._run_mcq_provider_batch(provider_batch_items, batch_index, language)
        combined = local_results + provider_results
        combined.sort(key=lambda result: int(result.metadata.get("question_index", 0)))
        return combined

    def _retrieve_mcq_batch_items(
        self,
        assignments: list[AssignedQuestion],
        retriever: HybridRetriever,
        embedding_strategy: str,
    ) -> list[MCQBatchItem]:
        if not assignments:
            return []
        self._ensure_artifact_cache(retriever)
        preferred_names_by_qid = {assignment.question.question_id: (self._mcq_preferred_chain(assignment) or None) for assignment in assignments}
        query_mode = self.config.mcq_query_retrieval_mode
        local_evidence: dict[str, list[RetrievedEvidence]] = {}
        local_difficulty: dict[str, str] = {}
        ambiguity_rank: list[tuple[float, str]] = []
        for assignment in assignments:
            retrieval_started = monotonic_seconds()
            local_evidence[assignment.question.question_id] = retriever.search(
                assignment.question.raw_text,
                query_vector=None,
                language=assignment.question.detected_language,
                preferred_provider_names=preferred_names_by_qid[assignment.question.question_id],
                retrieval_mode="local_fast",
            )
            if self.config.legal_mcq_mode:
                local_evidence[assignment.question.question_id] = self._postprocess_legal_mcq_evidence(
                    assignment.question,
                    local_evidence[assignment.question.question_id],
                )
            self._add_stat("timing_retrieval_seconds", monotonic_seconds() - retrieval_started)
            self._add_stat("mcq_local_retrieval_count", 1)
            difficulty = self._classify_question_difficulty(assignment.question, local_evidence[assignment.question.question_id])
            if self.config.mcq_force_local_for_short and len(assignment.question.raw_text.split()) <= 12:
                difficulty = "easy"
            local_difficulty[assignment.question.question_id] = difficulty
            ambiguity_rank.append((_mcq_ambiguity_score(assignment.question, local_evidence[assignment.question.question_id]), assignment.question.question_id))
        if query_mode == "local_fast":
            return [
                MCQBatchItem(
                    assignment=assignment,
                    evidence=local_evidence[assignment.question.question_id],
                    question_difficulty=local_difficulty[assignment.question.question_id],
                    retrieval_mode_used="local_fast",
                )
                for assignment in assignments
            ]
        query_vectors: dict[str, list[float] | None] = {}
        hard_qids: list[str] = []
        if query_mode == "hybrid":
            hard_qids = [assignment.question.question_id for assignment in assignments]
        else:
            hard_qids = [qid for qid, difficulty in local_difficulty.items() if difficulty == "hard"]
            if self.config.mcq_hard_ratio_cap < 1.0 and hard_qids:
                cap_count = max(1, math.ceil(len(assignments) * max(0.0, self.config.mcq_hard_ratio_cap)))
                ambiguity_rank.sort(key=lambda item: item[0], reverse=True)
                allowed = {qid for _, qid in ambiguity_rank[:cap_count]}
                hard_qids = [qid for qid in hard_qids if qid in allowed]
        if hard_qids:
            query_texts = [assignment.question.raw_text for assignment in assignments if assignment.question.question_id in hard_qids]
            vectors = self._embed_queries_batch(query_texts, embedding_strategy)
            vector_iter = iter(vectors)
            for assignment in assignments:
                if assignment.question.question_id in hard_qids:
                    query_vectors[assignment.question.question_id] = next(vector_iter, None)
        batch_items: list[MCQBatchItem] = []
        for assignment in assignments:
            qid = assignment.question.question_id
            if qid in hard_qids:
                retrieval_started = monotonic_seconds()
                evidence = retriever.search(
                    assignment.question.raw_text,
                    query_vector=query_vectors.get(qid),
                    language=assignment.question.detected_language,
                    preferred_provider_names=preferred_names_by_qid[qid],
                    retrieval_mode="hybrid",
                )
                if self.config.legal_mcq_mode:
                    evidence = self._postprocess_legal_mcq_evidence(assignment.question, evidence)
                self._add_stat("timing_retrieval_seconds", monotonic_seconds() - retrieval_started)
                self._add_stat("mcq_hybrid_retrieval_count", 1)
                retrieval_mode_used = "hybrid"
            else:
                evidence = local_evidence[qid]
                retrieval_mode_used = "local_fast"
            batch_items.append(
                MCQBatchItem(
                    assignment=assignment,
                    evidence=evidence,
                    question_difficulty=local_difficulty.get(qid, self._classify_question_difficulty(assignment.question, evidence)),
                    retrieval_mode_used=retrieval_mode_used,
                )
            )
        return batch_items

    def _embed_queries_batch(self, question_texts: list[str], embedding_strategy: str) -> list[list[float] | None]:
        if not question_texts:
            return []
        uncached_indices: list[int] = []
        vectors: list[list[float] | None] = [None] * len(question_texts)
        if self.config.query_embed_cache:
            with self._query_embedding_lock:
                for index, question_text in enumerate(question_texts):
                    cached = self._query_embedding_cache.get(question_text)
                    if cached is not None:
                        vectors[index] = cached
                    else:
                        uncached_indices.append(index)
        else:
            uncached_indices = list(range(len(question_texts)))
        if uncached_indices:
            try:
                embedded = self.provider_manager.embed([question_texts[index] for index in uncached_indices], strategy=embedding_strategy)
            except Exception:
                embedded = []
            for offset, index in enumerate(uncached_indices):
                vector = embedded[offset] if offset < len(embedded) else None
                vectors[index] = vector
                if vector is not None and self.config.query_embed_cache:
                    with self._query_embedding_lock:
                        self._query_embedding_cache[question_texts[index]] = vector
        return vectors

    def _ensure_artifact_cache(self, retriever: HybridRetriever) -> None:
        cache_key = id(retriever.artifacts)
        if self._artifact_cache_key == cache_key:
            return
        chunk_by_id: dict[str, DocumentChunk] = {}
        chunks_by_record_id: dict[str, list[DocumentChunk]] = {}
        for chunk in retriever.artifacts.chunks:
            chunk_by_id[chunk.chunk_id] = chunk
            record_id = str((chunk.metadata or {}).get("record_id") or "").strip()
            if record_id:
                chunks_by_record_id.setdefault(record_id, []).append(chunk)
        for record_chunks in chunks_by_record_id.values():
            record_chunks.sort(
                key=lambda item: (
                    int((item.metadata or {}).get("paragraph_index", 10**9)),
                    str(item.location),
                )
            )
        self._artifact_cache_key = cache_key
        self._chunk_by_id = chunk_by_id
        self._chunks_by_record_id = chunks_by_record_id

    def _postprocess_legal_mcq_evidence(
        self,
        question: QuestionItem,
        evidence: list[RetrievedEvidence],
    ) -> list[RetrievedEvidence]:
        if not evidence:
            return evidence
        processed = evidence
        if self.config.legal_topic_boost:
            processed, boosted = _apply_legal_topic_boost(question.raw_text, processed)
            if boosted:
                self._add_stat("legal_topic_boost_count", 1)
        if self.config.legal_context_expansion:
            expanded, expanded_used = self._expand_legal_record_context(question, processed)
            if expanded_used:
                self._add_stat("legal_context_expansion_count", 1)
            processed = expanded
        return processed

    def _expand_legal_record_context(
        self,
        question: QuestionItem,
        evidence: list[RetrievedEvidence],
    ) -> tuple[list[RetrievedEvidence], bool]:
        if not evidence:
            return evidence, False
        top = evidence[0]
        record_id = str((top.metadata or {}).get("record_id") or "").strip()
        if not record_id:
            return evidence, False
        siblings = self._chunks_by_record_id.get(record_id, [])
        if len(siblings) <= 1:
            return evidence, False
        top_paragraph = int((top.metadata or {}).get("paragraph_index", 0) or 0)
        selected: list[RetrievedEvidence] = list(evidence)
        seen = {item.chunk_id for item in evidence}
        additions = 0
        for sibling in siblings:
            if sibling.chunk_id in seen:
                continue
            sibling_paragraph = int((sibling.metadata or {}).get("paragraph_index", 0) or 0)
            close_enough = top_paragraph > 0 and sibling_paragraph > 0 and abs(sibling_paragraph - top_paragraph) <= max(1, self.config.max_context_expansion_chunks)
            lexical_hint = _token_overlap(question.raw_text, sibling.text)
            title_hint = _token_overlap(question.raw_text, str((sibling.metadata or {}).get("record_title") or ""))
            if not close_enough and max(lexical_hint, title_hint) < 0.16:
                continue
            selected.append(
                RetrievedEvidence(
                    chunk_id=sibling.chunk_id,
                    text=sibling.text,
                    source_path=sibling.source_path,
                    location=sibling.location,
                    fused_score=max(0.0, top.fused_score - 0.02 * (additions + 1)),
                    rerank_score=max(0.0, top.rerank_score - 0.03 * (additions + 1)),
                    lexical_score=max(0.0, top.lexical_score - 0.05 * (additions + 1)),
                    dense_score=top.dense_score,
                    reranker_used=top.reranker_used,
                    metadata=dict(sibling.metadata or {}),
                )
            )
            additions += 1
            if additions >= self.config.max_context_expansion_chunks:
                break
        selected.sort(key=lambda item: item.rerank_score, reverse=True)
        return selected, additions > 0

    def _run_mcq_provider_batch(self, batch_items: list[MCQBatchItem], batch_index: int, language: str, split_depth: int = 0) -> list[AnswerResult]:
        if not batch_items:
            return []
        first = batch_items[0]
        preferred_names = self._mcq_preferred_chain(first.assignment) or None
        request_items = [_mcq_batch_payload(item) for item in batch_items]
        self._add_stat("mcq_batch_request_count", 1)
        self._add_stat("mcq_total_batched_question_count", len(batch_items))
        answer_started = monotonic_seconds()
        try:
            response = self.provider_manager.answer_mcq_batch(request_items, language, mode=self.config.answer_mode, preferred_names=preferred_names)
            self._add_stat("timing_batch_answer_seconds", monotonic_seconds() - answer_started)
            if response.metadata.get("provider_failures"):
                self._add_stat("provider_fallback_count", len(response.metadata.get("provider_failures", [])))
            parsed_answers = response.metadata.get("answers", [])
            validated = self._validate_mcq_batch_answers(batch_items, parsed_answers)
            return [
                self._build_mcq_answer_result(
                    item,
                    selected_text=validated[item.assignment.question.question_id]["answer_text"],
                    provider_name=response.provider_name,
                    confidence=validated[item.assignment.question.question_id]["confidence"],
                    mcq_answer_source="batch_provider",
                    batch_index=batch_index,
                    batched_with_count=len(batch_items),
                    provider_metadata=response.metadata,
                )
                for item in batch_items
            ]
        except Exception:
            self._add_stat("timing_fallback_seconds", monotonic_seconds() - answer_started)
            if len(batch_items) == 1:
                self._add_stat("mcq_single_fallback_count", 1)
                return [self._answer_single_mcq_fallback(batch_items[0], batch_index, language)]
            if split_depth >= self.config.mcq_max_batch_splits:
                self._add_stat("mcq_single_fallback_count", len(batch_items))
                return [self._answer_single_mcq_fallback(item, batch_index + index, language) for index, item in enumerate(batch_items)]
            self._add_stat("mcq_batch_split_count", 1)
            midpoint = max(1, len(batch_items) // 2)
            left = self._run_mcq_provider_batch(batch_items[:midpoint], batch_index, language, split_depth=split_depth + 1)
            right = self._run_mcq_provider_batch(batch_items[midpoint:], batch_index + 1, language, split_depth=split_depth + 1)
            return left + right

    def _validate_mcq_batch_answers(self, batch_items: list[MCQBatchItem], answers: list[dict]) -> dict[str, dict]:
        if len(answers) != len(batch_items):
            raise RuntimeError("Invalid MCQ batch answer count")
        answer_map: dict[str, dict] = {}
        expected_ids = {item.assignment.question.question_id for item in batch_items}
        for raw in answers:
            if not isinstance(raw, dict):
                raise RuntimeError("Invalid MCQ batch answer item")
            question_id = str(raw.get("question_id", "")).strip()
            if question_id not in expected_ids:
                raise RuntimeError("Unexpected MCQ batch question_id")
            item = next(item for item in batch_items if item.assignment.question.question_id == question_id)
            options = item.assignment.question.options or []
            answer_text = _normalize_mcq_output(str(raw.get("answer_text") or raw.get("answer_label") or ""), options)
            if answer_text not in options:
                raise RuntimeError("MCQ batch answer could not be normalized")
            answer_map[question_id] = {
                "answer_text": answer_text,
                "answer_label": _option_label_from_options(answer_text, options),
                "confidence": clamp(float(raw.get("confidence", 0.65))),
            }
        return answer_map

    def _answer_single_mcq_fallback(self, item: MCQBatchItem, batch_index: int, language: str) -> AnswerResult:
        question = item.assignment.question
        answer_started = monotonic_seconds()
        answer = self.provider_manager.answer_mcq(
            question.raw_text,
            question.options or [],
            [evidence.text for evidence in item.evidence],
            language,
            mode=self.config.answer_mode,
            preferred_names=self._mcq_preferred_chain(item.assignment) or None,
        )
        self._add_stat("timing_fallback_seconds", monotonic_seconds() - answer_started)
        if answer.metadata.get("provider_failures"):
            self._add_stat("provider_fallback_count", len(answer.metadata.get("provider_failures", [])))
        selected_text = _normalize_mcq_output(answer.text, question.options or [])
        return self._build_mcq_answer_result(
            item,
            selected_text=selected_text,
            provider_name=answer.provider_name,
            confidence=answer.confidence,
            mcq_answer_source="single_provider_fallback",
            batch_index=batch_index,
            batched_with_count=1,
            provider_metadata=answer.metadata,
        )

    def benchmark(self, exam_dir: Path, question_path: Path, out_dir: Path) -> dict:
        started_at = utc_now_iso()
        started_timer = monotonic_seconds()
        ensure_dir(out_dir)
        chunking_strategies = _env_list("RAG_BENCHMARK_CHUNKING_STRATEGIES", [self.config.chunking.strategy])
        retrieval_presets = _env_list("RAG_BENCHMARK_RETRIEVAL_PRESETS", [self.config.retrieval.retrieval_preset])
        rerankers = _env_list("RAG_BENCHMARK_RERANKERS", [self.config.retrieval.reranker_strategy])
        matrix: list[dict] = []

        for chunking_strategy in chunking_strategies:
            for retrieval_preset in retrieval_presets:
                for reranker in rerankers:
                    run_config = replace(
                        self.config,
                        chunking=replace(self.config.chunking, strategy=chunking_strategy),
                        retrieval=replace(
                            self.config.retrieval,
                            retrieval_preset=retrieval_preset,
                            reranker_strategy=reranker,
                        ),
                    )
                    _apply_retrieval_preset(run_config)
                    pipeline = ExamRAGPipeline(run_config, self.provider_manager)
                    combo_name = f"{chunking_strategy}__{retrieval_preset}__{reranker}"
                    combo_out = out_dir / f"{combo_name}.csv"
                    summary = pipeline.answer(exam_dir, question_path, combo_out)
                    matrix.append(
                        {
                            "combo": combo_name,
                            "chunking_strategy": chunking_strategy,
                            "retrieval_preset": retrieval_preset,
                            "reranker_strategy": reranker,
                            "average_confidence": summary["average_confidence"],
                            "flagged_count": summary["flagged_count"],
                            "question_count": summary["question_count"],
                            "providers_used": ",".join(summary["providers_used"]),
                            "output_path": str(combo_out),
                        }
                    )

        comparison_path = out_dir / "benchmark_summary.csv"
        with comparison_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "combo",
                    "chunking_strategy",
                    "retrieval_preset",
                    "reranker_strategy",
                    "average_confidence",
                    "flagged_count",
                    "question_count",
                    "providers_used",
                    "output_path",
                ],
            )
            writer.writeheader()
            writer.writerows(matrix)
        return {
            "started_at": started_at,
            "completed_at": utc_now_iso(),
            "elapsed_seconds": round(monotonic_seconds() - started_timer, 3),
            "benchmark_count": len(matrix),
            "benchmark_summary_path": str(comparison_path),
            "runs": matrix,
        }

    def review(self, run_dir: Path) -> dict:
        started_at = utc_now_iso()
        started_timer = monotonic_seconds()
        answers_path = run_dir / "answers.jsonl"
        if not answers_path.exists():
            raise FileNotFoundError(f"Missing answers file: {answers_path}")
        flagged: list[dict] = []
        with answers_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                if payload.get("review_flag"):
                    flagged.append(payload)
        flagged.sort(key=lambda item: item.get("confidence", 0.0))
        return {
            "started_at": started_at,
            "completed_at": utc_now_iso(),
            "elapsed_seconds": round(monotonic_seconds() - started_timer, 3),
            "run_dir": str(run_dir),
            "flagged_count": len(flagged),
            "review_path": str(run_dir / "review.csv"),
            "flagged": flagged,
        }

    def _assign_questions(self, questions: list[QuestionItem]) -> list[AssignedQuestion]:
        provider_names = self.provider_manager.get_dispatchable_provider_names()
        assignments: list[AssignedQuestion] = []
        for index, question in enumerate(questions):
            assigned_provider = None
            fallback_chain: list[str] = []
            if provider_names and self.config.provider_dispatch_strategy == "round_robin":
                assigned_provider = provider_names[index % len(provider_names)]
                fallback_chain = self.provider_manager.build_fallback_chain(assigned_provider)
            assignments.append(
                AssignedQuestion(
                    index=index,
                    question=question,
                    assigned_provider=assigned_provider,
                    fallback_chain=fallback_chain,
                )
            )
        return assignments

    def _mcq_preferred_chain(self, assignment: AssignedQuestion) -> list[str]:
        if not self.config.mcq_speed_mode_v2:
            return assignment.fallback_chain
        dispatchable = self.provider_manager.get_dispatchable_provider_names()
        primary = self.config.mcq_primary_provider or (dispatchable[0] if dispatchable else assignment.assigned_provider)
        ordered: list[str] = []
        for name in [primary, *self.config.mcq_fallback_providers, *(dispatchable or [])]:
            if name and name not in ordered:
                ordered.append(name)
        return ordered or assignment.fallback_chain

    def _answer_assigned_question(self, assignment: AssignedQuestion, retriever: HybridRetriever, embedding_strategy: str) -> AnswerResult:
        question = assignment.question
        retrieval_mode_used = self.config.retrieval.query_retrieval_mode
        evidence = self._retrieve_for_question(question, retriever, embedding_strategy, assignment.fallback_chain)
        evidence, evidence_meta = self._postprocess_evidence(question, evidence, retriever)
        question_difficulty = self._classify_question_difficulty(question, evidence)
        if self.config.retrieval.query_retrieval_mode == "adaptive":
            retrieval_mode_used = "local_fast" if question_difficulty == "easy" else "hybrid"
        return self._answer_one(
            question,
            evidence,
            embedding_strategy=embedding_strategy,
            assigned_provider=assignment.assigned_provider,
            fallback_chain=assignment.fallback_chain,
            question_index=assignment.index,
            question_difficulty=question_difficulty,
            retrieval_mode_used=retrieval_mode_used,
            evidence_meta=evidence_meta,
        )

    def _postprocess_evidence(
        self,
        question: QuestionItem,
        evidence: list[RetrievedEvidence],
        retriever: HybridRetriever,
    ) -> tuple[list[RetrievedEvidence], dict[str, object]]:
        meta: dict[str, object] = {
            "context_expanded": False,
            "expanded_from_locations": [],
            "exact_term_match_found": False,
            "exact_term_match_in_expanded": False,
            "definition_extractor_used": False,
            "missing_evidence_blocked": False,
            "extraction_strategy_used": None,
            "weak_evidence": False,
            "weak_evidence_reasons": [],
            "weak_evidence_score": 0.0,
            "knowledge_fallback_requested": False,
            "knowledge_fallback_used": False,
            "extractive_rejected_for_subject_mismatch": False,
            "generic_chunk_penalty_applied": False,
            "forced_provider_for_definition": False,
        }
        if question.detected_type != "short_answer" or not evidence:
            return evidence, meta
        if self.config.context_expansion_for_definitions and _should_expand_definition_context(question.raw_text, evidence):
            expanded, expanded_from = _expand_definition_context(
                question.raw_text,
                evidence,
                retriever.artifacts.chunks,
                self.config.max_context_expansion_chunks,
            )
            if expanded_from:
                meta["context_expanded"] = True
                meta["expanded_from_locations"] = expanded_from
                self._add_stat("context_expansion_count", 1)
                evidence = expanded
        term = _extract_question_subject(question.raw_text)
        if term:
            match_original = _evidence_has_exact_term_match(term, evidence[: max(1, len(evidence) - len(meta["expanded_from_locations"]))] if meta["context_expanded"] else evidence)
            match_any = _evidence_has_exact_term_match(term, evidence)
            meta["exact_term_match_found"] = match_any
            meta["exact_term_match_in_expanded"] = match_any and not match_original
        if self.config.generic_chunk_penalty:
            penalized_evidence, penalty_applied = _penalize_generic_chunks(question.raw_text, evidence)
            evidence = penalized_evidence
            meta["generic_chunk_penalty_applied"] = penalty_applied
            if penalty_applied:
                self._add_stat("generic_chunk_penalty_count", 1)
        return evidence, meta

    def _provider_preferences_for_question(
        self,
        question_difficulty: str,
        fallback_chain: list[str] | None = None,
        prefer_hard_chain: bool = False,
    ) -> list[str] | None:
        configured = self.config.hard_preferred_providers if prefer_hard_chain or question_difficulty == "hard" else self.config.easy_preferred_providers
        ordered: list[str] = []
        for name in [*(configured or []), *((fallback_chain or []))]:
            if name and name not in ordered:
                ordered.append(name)
        return ordered or (fallback_chain or None)

    def _retrieve_for_question(
        self,
        question: QuestionItem,
        retriever: HybridRetriever,
        embedding_strategy: str,
        fallback_chain: list[str],
    ) -> list[RetrievedEvidence]:
        preferred_names = fallback_chain or None
        if self.config.term_query_expansion and question.detected_type == "short_answer":
            enriched = self._retrieve_with_term_expansion(question, retriever, embedding_strategy, preferred_names)
            if enriched is not None:
                return enriched
        query_mode = self.config.retrieval.query_retrieval_mode
        if query_mode == "local_fast":
            return retriever.search(
                question.raw_text,
                query_vector=None,
                language=question.detected_language,
                preferred_provider_names=preferred_names,
                retrieval_mode="local_fast",
            )
        if query_mode == "hybrid":
            query_vector = self._get_query_vector(question.raw_text, embedding_strategy)
            return retriever.search(
                question.raw_text,
                query_vector=query_vector,
                language=question.detected_language,
                preferred_provider_names=preferred_names,
                retrieval_mode="hybrid",
            )
        local_evidence = retriever.search(
            question.raw_text,
            query_vector=None,
            language=question.detected_language,
            preferred_provider_names=preferred_names,
            retrieval_mode="local_fast",
        )
        if self._classify_question_difficulty(question, local_evidence) == "easy":
            return local_evidence
        query_vector = self._get_query_vector(question.raw_text, embedding_strategy)
        return retriever.search(
            question.raw_text,
            query_vector=query_vector,
            language=question.detected_language,
            preferred_provider_names=preferred_names,
            retrieval_mode="hybrid",
        )

    def _retrieve_with_term_expansion(
        self,
        question: QuestionItem,
        retriever: HybridRetriever,
        embedding_strategy: str,
        preferred_names: list[str] | None,
    ) -> list[RetrievedEvidence] | None:
        subject_queries = _subject_queries(question.raw_text)
        if not subject_queries:
            return None
        query_mode = self.config.retrieval.query_retrieval_mode
        base_results: list[RetrievedEvidence] = []
        if query_mode == "local_fast":
            base_results = retriever.search(
                question.raw_text,
                query_vector=None,
                language=question.detected_language,
                preferred_provider_names=preferred_names,
                retrieval_mode="local_fast",
            )
        elif query_mode == "hybrid":
            query_vector = self._get_query_vector(question.raw_text, embedding_strategy)
            base_results = retriever.search(
                question.raw_text,
                query_vector=query_vector,
                language=question.detected_language,
                preferred_provider_names=preferred_names,
                retrieval_mode="hybrid",
            )
        else:
            local_results = retriever.search(
                question.raw_text,
                query_vector=None,
                language=question.detected_language,
                preferred_provider_names=preferred_names,
                retrieval_mode="local_fast",
            )
            if self._classify_question_difficulty(question, local_results) == "easy":
                base_results = local_results
            else:
                query_vector = self._get_query_vector(question.raw_text, embedding_strategy)
                base_results = retriever.search(
                    question.raw_text,
                    query_vector=query_vector,
                    language=question.detected_language,
                    preferred_provider_names=preferred_names,
                    retrieval_mode="hybrid",
                )
        merged = _merge_term_query_results(question.raw_text, base_results, [])
        for subject_query in subject_queries:
            local_hits = retriever.search(
                subject_query,
                query_vector=None,
                language=question.detected_language,
                preferred_provider_names=preferred_names,
                retrieval_mode="local_fast",
            )
            merged = _merge_term_query_results(question.raw_text, merged, local_hits)
        return merged

    def _get_query_vector(self, question_text: str, embedding_strategy: str) -> list[float] | None:
        if self.config.retrieval.query_retrieval_mode == "local_fast":
            return None
        if self.config.query_embed_cache:
            with self._query_embedding_lock:
                cached = self._query_embedding_cache.get(question_text)
            if cached is not None:
                return cached
        try:
            vector = self.provider_manager.embed([question_text], strategy=embedding_strategy)[0]
        except Exception:
            return None
        if self.config.query_embed_cache:
            with self._query_embedding_lock:
                self._query_embedding_cache[question_text] = vector
        return vector

    def _classify_question_difficulty(self, question: QuestionItem, evidence: list[RetrievedEvidence]) -> str:
        if question.detected_type == "long_answer":
            return "hard"
        if not evidence:
            return "hard"
        subject = _extract_question_subject(question.raw_text)
        exact_term_match = _evidence_has_exact_term_match(subject, evidence[:2]) if subject else False
        top_is_generic = _is_generic_chunk(question.raw_text, evidence[0].text) if evidence else False
        top_score = evidence[0].rerank_score
        second_score = evidence[1].rerank_score if len(evidence) > 1 else 0.0
        gap = top_score - second_score
        overlap = _token_overlap(question.raw_text, evidence[0].text)
        lower = question.raw_text.lower()
        multi_hop = any(term in lower for term in ["compare", "difference", "relationship", "why", "how", "explain", "analyze"])
        if question.detected_type == "multiple_choice" and question.options:
            mcq_scores = _score_mcq_options(question.raw_text, question.options, evidence)
            top_option = mcq_scores[0][1] if mcq_scores else 0.0
            next_option = mcq_scores[1][1] if len(mcq_scores) > 1 else 0.0
            if top_option >= 0.42 and (top_option - next_option) >= 0.12 and overlap >= 0.18:
                return "easy"
            return "hard"
        if multi_hop:
            return "hard"
        if _is_definition_or_list_question(question.raw_text):
            if not exact_term_match or top_is_generic or gap < 0.03:
                return "hard"
        return "easy" if top_score >= 0.12 and gap >= 0.015 and overlap >= 0.18 else "hard"

    def _answer_one(
        self,
        question: QuestionItem,
        evidence: list[RetrievedEvidence],
        embedding_strategy: str,
        assigned_provider: str | None = None,
        fallback_chain: list[str] | None = None,
        question_index: int | None = None,
        question_difficulty: str = "hard",
        retrieval_mode_used: str = "hybrid",
        evidence_meta: dict[str, object] | None = None,
    ) -> AnswerResult:
        evidence_meta = dict(evidence_meta or {})
        evidence_texts = [item.text for item in evidence]
        language = self.config.output_language_override or question.detected_language
        weak_evidence, weak_evidence_reasons, weak_evidence_score = _assess_weak_evidence(question, evidence, evidence_meta)
        evidence_meta["weak_evidence"] = weak_evidence
        evidence_meta["weak_evidence_reasons"] = weak_evidence_reasons
        evidence_meta["weak_evidence_score"] = weak_evidence_score
        knowledge_fallback_requested = (
            weak_evidence
            and question.detected_type != "multiple_choice"
            and self._reserve_knowledge_fallback(weak_evidence_score)
        )
        evidence_meta["knowledge_fallback_requested"] = knowledge_fallback_requested
        preferred_names = self._provider_preferences_for_question(
            question_difficulty,
            fallback_chain,
            prefer_hard_chain=knowledge_fallback_requested,
        )
        effective_answer_mode = self._effective_answer_mode(question_difficulty, weak_evidence=knowledge_fallback_requested)
        answer_policy = "provider_answer"
        if question.detected_type == "multiple_choice" and question.options:
            fast_choice = None
            if self.config.mcq_fast_path and question_difficulty == "easy":
                fast_choice = _select_fast_mcq_option(question.raw_text, question.options, evidence)
            if fast_choice is not None:
                answer = _direct_answer_response(fast_choice, provider_name="mcq_fast_path", confidence=0.72)
                answer_policy = "direct_extractive"
            elif self.config.legal_mcq_mode and self.config.option_scoring_only:
                scored_choice = _score_mcq_options(question.raw_text, question.options, evidence)
                selected_text = scored_choice[0][0] if scored_choice else question.options[0]
                selected_confidence = scored_choice[0][1] if scored_choice else 0.55
                answer = _direct_answer_response(selected_text, provider_name="mcq_option_scoring", confidence=max(0.55, selected_confidence))
                answer_policy = "option_scoring_only"
            else:
                answer = self.provider_manager.answer_mcq(
                    question.raw_text,
                    question.options,
                    evidence_texts,
                    language,
                    mode=effective_answer_mode,
                    preferred_names=preferred_names,
                )
                answer_policy = "provider_answer"
            answer.text = _normalize_mcq_output(answer.text, question.options)
            answer_mode = "multiple_choice"
        elif question.detected_type == "long_answer":
            synthesis_evidence = evidence_texts[:3] if effective_answer_mode == "grounded" else evidence_texts[:5]
            answer = self.provider_manager.answer_long(
                question.raw_text,
                synthesis_evidence,
                language,
                mode=effective_answer_mode,
                preferred_names=preferred_names,
            )
            answer.text = _normalize_long_answer(answer.text, mode=effective_answer_mode)
            answer_mode = "long_answer"
            answer_policy = "knowledge_fallback" if effective_answer_mode == "knowledge_fallback" else "provider_answer"
            if knowledge_fallback_requested:
                evidence_meta["knowledge_fallback_used"] = True
                self._add_stat("knowledge_fallback_count", 1)
        else:
            extracted_definition = None
            if self.config.definition_extractor and not knowledge_fallback_requested:
                extracted_definition = _extract_definition_or_list_answer(question.raw_text, evidence)
            extractive_evidence = _extractive_candidates(question.raw_text, evidence)
            short_evidence = extractive_evidence or (evidence_texts[:2] if effective_answer_mode == "grounded" else evidence_texts[:4])
            if extracted_definition is not None:
                answer = _direct_answer_response(extracted_definition["text"], provider_name="definition_extractor", confidence=extracted_definition["confidence"])
                answer_policy = "rule_extractive"
                evidence_meta["definition_extractor_used"] = True
                evidence_meta["extraction_strategy_used"] = extracted_definition["strategy"]
                self._add_stat("definition_rule_extract_count", 1)
                if evidence_meta.get("context_expanded") and extracted_definition.get("used_expanded_context"):
                    self._add_stat("context_expansion_helped_count", 1)
            elif (
                question_difficulty == "easy"
                and self.config.easy_question_policy == "extractive_first"
                and extractive_evidence
                and _token_overlap(question.raw_text, extractive_evidence[0]) >= 0.22
                and self._can_use_direct_extractive(question, evidence, extractive_evidence[0], evidence_meta)
            ):
                answer = _direct_answer_response(extractive_evidence[0], provider_name="extractive", confidence=0.7)
                answer_policy = "direct_extractive"
                evidence_meta["extraction_strategy_used"] = "extractive_sentence"
            else:
                if (
                    self.config.force_provider_for_weak_definitions
                    and _is_definition_or_list_question(question.raw_text)
                    and (
                        not evidence_meta.get("exact_term_match_found")
                        or evidence_meta.get("generic_chunk_penalty_applied")
                    )
                    and not knowledge_fallback_requested
                ):
                    evidence_meta["forced_provider_for_definition"] = True
                    self._add_stat("forced_provider_for_definition_count", 1)
                answer = self.provider_manager.answer_short(
                    question.raw_text,
                    short_evidence,
                    language,
                    mode=effective_answer_mode,
                    preferred_names=preferred_names,
                )
                answer_policy = "knowledge_fallback" if effective_answer_mode == "knowledge_fallback" else "provider_answer"
                if (
                    effective_answer_mode != "knowledge_fallback"
                    and
                    self.config.missing_evidence_guard
                    and _looks_like_missing_evidence_answer(answer.text)
                    and evidence_meta.get("exact_term_match_found")
                ):
                    guarded_definition = _extract_definition_or_list_answer(question.raw_text, evidence)
                    if guarded_definition is not None:
                        answer = _direct_answer_response(guarded_definition["text"], provider_name="definition_extractor", confidence=guarded_definition["confidence"])
                        answer.metadata["provider_failures"] = list((answer.metadata or {}).get("provider_failures", []))
                        answer_policy = "rule_extractive"
                        evidence_meta["definition_extractor_used"] = True
                        evidence_meta["missing_evidence_blocked"] = True
                        evidence_meta["extraction_strategy_used"] = guarded_definition["strategy"]
                        self._add_stat("definition_rule_extract_count", 1)
                        self._add_stat("missing_evidence_guard_count", 1)
                        if evidence_meta.get("context_expanded") and guarded_definition.get("used_expanded_context"):
                            self._add_stat("context_expansion_helped_count", 1)
                if knowledge_fallback_requested:
                    evidence_meta["knowledge_fallback_used"] = True
                    self._add_stat("knowledge_fallback_count", 1)
            normalize_mode = "freeform" if effective_answer_mode == "knowledge_fallback" else effective_answer_mode
            answer.text = _normalize_short_answer(answer.text, mode=normalize_mode)
            answer_mode = "short_answer"

        verify_decision = self._should_verify(question, evidence, answer, question_difficulty, evidence_meta)
        verification_skipped = not verify_decision
        if verify_decision:
            with self._verify_semaphore:
                verification = self.provider_manager.verify(
                    question.raw_text,
                    answer.text,
                    evidence_texts,
                    language,
                    preferred_names=preferred_names,
                )
            answer_policy = "provider_answer_with_verify" if answer_policy != "direct_extractive" else "direct_extractive"
        else:
            verification = _skipped_verification_response()
        retrieval_score = sum(item.rerank_score for item in evidence[:3]) / max(1, min(3, len(evidence)))
        verification_weight = 0.20 if not verification_skipped else 0.0
        answer_weight = 0.35 if not verification_skipped else 0.55
        retrieval_weight = 0.45 if not verification_skipped else 0.45
        confidence = clamp(retrieval_weight * retrieval_score + answer_weight * answer.confidence + verification_weight * verification.confidence)

        review_reasons: list[str] = []
        if not evidence:
            review_reasons.append("no_evidence")
        if confidence < self.config.retrieval.low_confidence_threshold:
            review_reasons.append("low_confidence")
        if question.detected_type == "short_answer" and len(answer.text.split()) > 25:
            review_reasons.append("verbose_short_answer")
        if question.detected_type == "multiple_choice" and question.options:
            if answer.text not in question.options:
                matched = [option for option in question.options if option.lower() in answer.text.lower()]
                if matched:
                    answer.text = matched[0]
                else:
                    review_reasons.append("ambiguous_mcq")
        if verification.text == "unsupported":
            review_reasons.append("weak_support")
        elif verification.text == "partially_supported":
            review_reasons.append("partial_support")
        if _looks_like_missing_evidence_answer(answer.text) and evidence_meta.get("exact_term_match_found"):
            review_reasons.append("missing_evidence_guard")
        if verification.metadata.get("contradiction"):
            review_reasons.append("contradiction")

        return AnswerResult(
            question_id=question.question_id,
            final_answer=answer.text,
            confidence=confidence,
            answer_mode=answer_mode,
            provider_used=answer.provider_name,
            review_flag=bool(review_reasons),
            review_reason=";".join(review_reasons) if review_reasons else None,
            verification_status=verification.text,
            detected_language=question.detected_language,
            detected_type=question.detected_type,
            evidence=evidence,
            metadata={
                "question": question.raw_text,
                "options": question.options,
                "provider_metadata": answer.metadata,
                "verification_provider": verification.provider_name,
                "verification_confidence": verification.confidence,
                "verification_contradiction": verification.metadata.get("contradiction", False),
                "retrieval_preset": self.config.retrieval.retrieval_preset,
                "embedding_strategy": embedding_strategy,
                "reranker_strategy": self.config.retrieval.reranker_strategy,
                "reranker_used": evidence[0].reranker_used if evidence else self.config.retrieval.reranker_strategy,
                "answer_mode": effective_answer_mode,
                "question_difficulty": question_difficulty,
                "query_retrieval_mode_used": retrieval_mode_used,
                "verification_policy_used": self.config.verification_policy,
                "answer_policy_used": answer_policy,
                "verification_skipped": verification_skipped,
                "question_index": question_index,
                "assigned_provider": assigned_provider,
                "fallback_chain": fallback_chain or [],
                "fallback_count": len(answer.metadata.get("provider_failures", [])),
                "fallback_path": [failure.split(":", 1)[0] for failure in answer.metadata.get("provider_failures", [])],
                "definition_extractor_used": bool(evidence_meta.get("definition_extractor_used")),
                "context_expanded": bool(evidence_meta.get("context_expanded")),
                "exact_term_match_found": bool(evidence_meta.get("exact_term_match_found")),
                "missing_evidence_blocked": bool(evidence_meta.get("missing_evidence_blocked")),
                "weak_evidence": bool(evidence_meta.get("weak_evidence")),
                "weak_evidence_reasons": list(evidence_meta.get("weak_evidence_reasons", [])),
                "weak_evidence_score": float(evidence_meta.get("weak_evidence_score", 0.0)),
                "knowledge_fallback_requested": bool(evidence_meta.get("knowledge_fallback_requested")),
                "knowledge_fallback_used": bool(evidence_meta.get("knowledge_fallback_used")),
                "extractive_rejected_for_subject_mismatch": bool(evidence_meta.get("extractive_rejected_for_subject_mismatch")),
                "generic_chunk_penalty_applied": bool(evidence_meta.get("generic_chunk_penalty_applied")),
                "forced_provider_for_definition": bool(evidence_meta.get("forced_provider_for_definition")),
                "expanded_from_locations": evidence_meta.get("expanded_from_locations", []),
                "extraction_strategy_used": evidence_meta.get("extraction_strategy_used"),
            },
        )

    def _effective_answer_mode(self, question_difficulty: str, weak_evidence: bool = False) -> str:
        if weak_evidence:
            return "knowledge_fallback"
        if question_difficulty == "hard" and self.config.hard_question_answer_mode:
            return self.config.hard_question_answer_mode
        return self.config.answer_mode

    def _build_mcq_answer_result(
        self,
        item: MCQBatchItem,
        selected_text: str,
        provider_name: str,
        confidence: float,
        mcq_answer_source: str,
        batch_index: int,
        batched_with_count: int,
        local_margin: float | None = None,
        provider_metadata: dict | None = None,
    ) -> AnswerResult:
        question = item.assignment.question
        options = question.options or []
        selected_text = _normalize_mcq_output(selected_text, options)
        selected_label = _option_label_from_options(selected_text, options)
        final_answer = selected_text if self.config.mcq_output_format == "text" else selected_label
        verify_decision = self._should_verify_fast_mcq(item, selected_text, confidence, mcq_answer_source)
        evidence_texts = [evidence.text for evidence in item.evidence]
        if verify_decision:
            verify_started = monotonic_seconds()
            with self._verify_semaphore:
                verification = self.provider_manager.verify(
                    question.raw_text,
                    selected_text,
                    evidence_texts,
                    self.config.output_language_override or question.detected_language,
                    preferred_names=self._mcq_preferred_chain(item.assignment) or None,
                )
            self._add_stat("timing_verify_seconds", monotonic_seconds() - verify_started)
            if verification.metadata.get("provider_failures"):
                self._add_stat("provider_fallback_count", len(verification.metadata.get("provider_failures", [])))
        else:
            verification = _skipped_verification_response()
        verification_skipped = not verify_decision
        retrieval_score = sum(evidence.rerank_score for evidence in item.evidence[:3]) / max(1, min(3, len(item.evidence)))
        verification_weight = 0.20 if not verification_skipped else 0.0
        answer_weight = 0.35 if not verification_skipped else 0.55
        final_confidence = clamp(0.45 * retrieval_score + answer_weight * confidence + verification_weight * verification.confidence)
        review_reasons: list[str] = []
        if not item.evidence:
            review_reasons.append("no_evidence")
        if final_confidence < self.config.retrieval.low_confidence_threshold:
            review_reasons.append("low_confidence")
        if verification.text == "unsupported":
            review_reasons.append("weak_support")
        elif verification.text == "partially_supported":
            review_reasons.append("partial_support")
        if verification.metadata.get("contradiction"):
            review_reasons.append("contradiction")
        if selected_text not in options:
            review_reasons.append("ambiguous_mcq")
        if mcq_answer_source == "local_score":
            self._add_stat("mcq_local_answer_count", 1)
        metadata = {
            "question": question.raw_text,
            "options": options,
            "provider_metadata": provider_metadata or {},
            "top_record_id": (item.evidence[0].metadata or {}).get("record_id") if item.evidence else None,
            "top_record_title": (item.evidence[0].metadata or {}).get("record_title") if item.evidence else None,
            "top_demuc_name": (item.evidence[0].metadata or {}).get("demuc_name") if item.evidence else None,
            "top_chude_name": (item.evidence[0].metadata or {}).get("chude_name") if item.evidence else None,
            "verification_provider": verification.provider_name,
            "verification_confidence": verification.confidence,
            "verification_contradiction": verification.metadata.get("contradiction", False),
            "retrieval_preset": self.config.retrieval.retrieval_preset,
            "embedding_strategy": "mcq_fast_mode",
            "reranker_strategy": self.config.retrieval.reranker_strategy,
            "reranker_used": item.evidence[0].reranker_used if item.evidence else self.config.retrieval.reranker_strategy,
            "answer_mode": self.config.answer_mode,
            "question_difficulty": item.question_difficulty,
            "query_retrieval_mode_used": item.retrieval_mode_used,
            "verification_policy_used": self.config.mcq_verification_policy,
            "answer_policy_used": "mcq_fast_mode",
            "verification_skipped": verification_skipped,
            "question_index": item.assignment.index,
            "assigned_provider": item.assignment.assigned_provider,
            "fallback_chain": item.assignment.fallback_chain or [],
            "fallback_count": len((provider_metadata or {}).get("provider_failures", [])),
            "fallback_path": [failure.split(":", 1)[0] for failure in (provider_metadata or {}).get("provider_failures", [])],
            "mcq_fast_mode": True,
            "mcq_speed_mode_v2": self.config.mcq_speed_mode_v2,
            "mcq_provider_routing_mode": "pinned_primary" if self.config.mcq_speed_mode_v2 else "round_robin",
            "mcq_answer_source": mcq_answer_source,
            "selected_label": selected_label,
            "selected_text": selected_text,
            "output_format_used": self.config.mcq_output_format,
            "batched_request_id": f"{item.assignment.assigned_provider or 'default'}-{batch_index}",
            "batch_index": batch_index,
            "batched_with_count": batched_with_count,
            "mcq_batch_request_size": batched_with_count,
            "mcq_provider_primary": (self._mcq_preferred_chain(item.assignment) or [None])[0],
            "mcq_provider_fallback_used": bool((provider_metadata or {}).get("provider_failures")),
        }
        if local_margin is not None:
            metadata["local_margin"] = local_margin
        return AnswerResult(
            question_id=question.question_id,
            final_answer=final_answer,
            confidence=final_confidence,
            answer_mode="multiple_choice",
            provider_used=provider_name,
            review_flag=bool(review_reasons),
            review_reason=";".join(review_reasons) if review_reasons else None,
            verification_status=verification.text,
            detected_language=question.detected_language,
            detected_type=question.detected_type,
            evidence=item.evidence,
            metadata=metadata,
        )

    def _should_verify_fast_mcq(self, item: MCQBatchItem, selected_text: str, confidence: float, mcq_answer_source: str) -> bool:
        policy = self.config.mcq_verification_policy
        if policy == "never":
            return False
        if policy == "always":
            return True
        if mcq_answer_source == "local_score":
            return False
        if selected_text not in (item.assignment.question.options or []):
            return True
        if confidence < 0.75:
            return True
        if item.evidence and item.evidence[0].rerank_score < self.config.retrieval.low_confidence_threshold:
            return True
        return False

    def _write_run(self, run_dir: Path, results: list[AnswerResult], questions: list[QuestionItem], out_path: Path) -> None:
        ensure_dir(out_path.parent)
        question_lookup = {question.question_id: question for question in questions}
        write_jsonl(run_dir / "answers.jsonl", (result.to_dict() for result in results))

        submission_rows = [
            {
                "question_id": result.question_id,
                "answer": self._submission_answer(question_lookup[result.question_id], result),
            }
            for result in results
        ]

        if out_path.suffix.lower() == ".json":
            write_json(out_path, submission_rows)
            write_json(run_dir / "submission.json", submission_rows)
        else:
            for destination in (out_path, run_dir / "submission.csv"):
                with destination.open("w", encoding="utf-8-sig", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["question_id", "answer"])
                    writer.writeheader()
                    for row in submission_rows:
                        writer.writerow(row)

        with (run_dir / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["question_id", "question", "detected_type", "detected_language", "answer", "confidence", "review_reason", "evidence_1", "evidence_2"],
            )
            writer.writeheader()
            flagged = sorted((item for item in results if item.review_flag), key=lambda item: item.confidence)
            for result in flagged[: self.config.retrieval.review_max_items]:
                question = question_lookup[result.question_id]
                writer.writerow(
                    {
                        "question_id": result.question_id,
                        "question": question.raw_text,
                        "detected_type": result.detected_type,
                        "detected_language": result.detected_language,
                        "answer": result.final_answer,
                        "confidence": f"{result.confidence:.3f}",
                        "review_reason": result.review_reason or "",
                        "evidence_1": result.evidence[0].text if len(result.evidence) > 0 else "",
                        "evidence_2": result.evidence[1].text if len(result.evidence) > 1 else "",
                    }
                )

    def _submission_answer(self, question: QuestionItem, result: AnswerResult) -> str:
        if question.options:
            selected_label = normalize_whitespace(str(result.metadata.get("selected_label", ""))).upper()
            if selected_label and len(selected_label) == 1 and "A" <= selected_label <= "Z":
                return selected_label
            normalized = _normalize_mcq_output(result.final_answer, question.options)
            if normalized in question.options:
                return _option_label_from_options(normalized, question.options)
            if len(result.final_answer.strip()) == 1:
                upper = result.final_answer.strip().upper()
                if "A" <= upper <= chr(64 + len(question.options)):
                    return upper
        return result.final_answer

    def _build_summary(self, run_dir: Path, results: list[AnswerResult], questions: list[QuestionItem], out_path: Path) -> dict:
        stats = self._stats_snapshot()
        flagged = [item for item in results if item.review_flag]
        easy_count = sum(1 for item in results if item.metadata.get("question_difficulty") == "easy")
        hard_count = sum(1 for item in results if item.metadata.get("question_difficulty") == "hard")
        verification_count = sum(1 for item in results if not item.metadata.get("verification_skipped", False))
        verification_skipped_count = len(results) - verification_count
        mcq_fast_count = sum(1 for item in results if item.metadata.get("mcq_fast_mode"))
        mcq_batch_count = sum(1 for item in results if item.metadata.get("mcq_answer_source") == "batch_provider")
        mcq_batch_request_count = int(stats["mcq_batch_request_count"])
        total_batched_questions = int(stats["mcq_total_batched_question_count"])
        average_mcq_batch_size = round(total_batched_questions / mcq_batch_request_count, 3) if mcq_batch_request_count else 0.0
        definition_rule_extract_count = int(stats["definition_rule_extract_count"])
        missing_evidence_guard_count = int(stats["missing_evidence_guard_count"])
        context_expansion_count = int(stats["context_expansion_count"])
        context_expansion_helped_count = int(stats["context_expansion_helped_count"])
        extractive_rejected_subject_mismatch_count = int(stats["extractive_rejected_subject_mismatch_count"])
        generic_chunk_penalty_count = int(stats["generic_chunk_penalty_count"])
        forced_provider_for_definition_count = int(stats["forced_provider_for_definition_count"])
        legal_topic_boost_count = int(stats["legal_topic_boost_count"])
        legal_context_expansion_count = int(stats["legal_context_expansion_count"])
        with self._knowledge_fallback_lock:
            knowledge_fallback_budget = self._knowledge_fallback_budget
            knowledge_fallback_used = self._knowledge_fallback_used
        return {
            "run_dir": str(run_dir),
            "question_count": len(questions),
            "flagged_count": len(flagged),
            "average_confidence": round(sum(result.confidence for result in results) / max(1, len(results)), 4),
            "providers_used": sorted({result.provider_used for result in results}),
            "chunking_strategy": self.config.chunking.strategy,
            "retrieval_preset": self.config.retrieval.retrieval_preset,
            "embedding_strategy": self.provider_manager.select_embedding_strategy(),
            "reranker_strategy": self.config.retrieval.reranker_strategy,
            "max_concurrent_questions": self.config.max_concurrent_questions,
            "provider_dispatch_strategy": self.config.provider_dispatch_strategy,
            "provider_concurrency": self.provider_manager.get_provider_concurrency_limits(),
            "query_retrieval_mode": self.config.retrieval.query_retrieval_mode,
            "term_query_expansion": self.config.term_query_expansion,
            "verification_policy": self.config.verification_policy,
            "easy_count": easy_count,
            "hard_count": hard_count,
            "verification_count": verification_count,
            "verification_skipped_count": verification_skipped_count,
            "mcq_fast_count": mcq_fast_count,
            "mcq_batch_count": mcq_batch_count,
            "mcq_batched_question_count": mcq_batch_count,
            "mcq_batch_request_count": mcq_batch_request_count,
            "mcq_batch_split_count": int(stats["mcq_batch_split_count"]),
            "mcq_single_fallback_count": int(stats["mcq_single_fallback_count"]),
            "mcq_local_answer_count": int(stats["mcq_local_answer_count"]),
            "mcq_hybrid_retrieval_count": int(stats["mcq_hybrid_retrieval_count"]),
            "mcq_local_retrieval_count": int(stats["mcq_local_retrieval_count"]),
            "average_mcq_batch_size": average_mcq_batch_size,
            "legal_mcq_mode": self.config.legal_mcq_mode,
            "legal_context_expansion": self.config.legal_context_expansion,
            "option_scoring_only": self.config.option_scoring_only,
            "legal_topic_boost": self.config.legal_topic_boost,
            "legal_topic_boost_count": legal_topic_boost_count,
            "legal_context_expansion_count": legal_context_expansion_count,
            "provider_fallback_count": int(stats["provider_fallback_count"]),
            "knowledge_fallback_count": int(stats["knowledge_fallback_count"]),
            "knowledge_fallback_budget": knowledge_fallback_budget,
            "knowledge_fallback_budget_used": knowledge_fallback_used,
            "definition_rule_extract_count": definition_rule_extract_count,
            "missing_evidence_guard_count": missing_evidence_guard_count,
            "context_expansion_count": context_expansion_count,
            "context_expansion_helped_count": context_expansion_helped_count,
            "extractive_rejected_subject_mismatch_count": extractive_rejected_subject_mismatch_count,
            "generic_chunk_penalty_count": generic_chunk_penalty_count,
            "forced_provider_for_definition_count": forced_provider_for_definition_count,
            "timing": {
                "retrieval_seconds": round(float(stats["timing_retrieval_seconds"]), 3),
                "batch_answer_seconds": round(float(stats["timing_batch_answer_seconds"]), 3),
                "verify_seconds": round(float(stats["timing_verify_seconds"]), 3),
                "fallback_seconds": round(float(stats["timing_fallback_seconds"]), 3),
            },
            "answer_mode": self.config.answer_mode,
            "hard_question_answer_mode": self.config.hard_question_answer_mode,
            "output_path": str(out_path),
        }

    def _can_use_direct_extractive(
        self,
        question: QuestionItem,
        evidence: list[RetrievedEvidence],
        candidate: str,
        evidence_meta: dict[str, object],
    ) -> bool:
        if not self.config.extractive_require_subject_match or not _is_definition_or_list_question(question.raw_text):
            return True
        subject = _extract_question_subject(question.raw_text)
        if not subject:
            return True
        if not _candidate_matches_subject(candidate, subject):
            evidence_meta["extractive_rejected_for_subject_mismatch"] = True
            self._add_stat("extractive_rejected_subject_mismatch_count", 1)
            return False
        top_text = evidence[0].text if evidence else ""
        if _is_generic_chunk(question.raw_text, top_text) and not _candidate_looks_like_definition(candidate, subject):
            evidence_meta["extractive_rejected_for_subject_mismatch"] = True
            self._add_stat("extractive_rejected_subject_mismatch_count", 1)
            return False
        return True

    def _should_verify(
        self,
        question: QuestionItem,
        evidence: list[RetrievedEvidence],
        answer,
        question_difficulty: str,
        evidence_meta: dict[str, object] | None = None,
    ) -> bool:
        if evidence_meta and evidence_meta.get("knowledge_fallback_used"):
            return False
        policy = self.config.verification_policy
        if policy == "never":
            return False
        if policy == "always":
            return True
        if question.detected_type == "long_answer":
            return self.config.long_answer_verify
        if question_difficulty == "hard":
            return True
        if answer.metadata.get("provider_failures"):
            return True
        if answer.confidence < 0.6:
            return True
        if question.detected_type == "multiple_choice" and question.options and answer.text not in question.options:
            return True
        if evidence and evidence[0].rerank_score < self.config.retrieval.low_confidence_threshold:
            return True
        return False


def _normalize_mcq_output(answer: str, options: list[str]) -> str:
    cleaned = strip_markup(answer)
    if cleaned in options:
        return cleaned
    upper = cleaned.upper()
    if len(upper) == 1 and "A" <= upper <= chr(64 + len(options)):
        return options[ord(upper) - 65]
    for option in options:
        if option.lower() == cleaned.lower() or option.lower() in cleaned.lower():
            return option
    return cleaned


def _direct_answer_response(text: str, provider_name: str, confidence: float) -> ProviderResponse:
    return ProviderResponse(text=strip_markup(text), provider_name=provider_name, confidence=confidence)


def _skipped_verification_response() -> ProviderResponse:
    return ProviderResponse(text="skipped", provider_name="skipped", confidence=0.0, metadata={"contradiction": False})


def _normalize_short_answer(answer: str, mode: str = "grounded", max_words: int = 18) -> str:
    words = strip_markup(answer).split()
    limit = max_words if mode == "grounded" else 40
    return " ".join(words[:limit])


def _normalize_long_answer(answer: str, mode: str = "grounded", max_sentences: int = 3) -> str:
    cleaned = strip_markup(answer)
    sentences = [normalize_whitespace(sentence) for sentence in cleaned.replace("!", ".").replace("?", ".").split(".") if normalize_whitespace(sentence)]
    limit = 2 if mode == "grounded" else max(4, max_sentences)
    return ". ".join(sentences[:limit]) + ("." if sentences else "")


def _looks_like_heading(text: str) -> bool:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return False
    if cleaned.startswith("#"):
        return True
    words = cleaned.split()
    if len(words) > 12:
        return False
    if cleaned.endswith((".", "!", "?")):
        return False
    if cleaned.endswith(":"):
        return True
    alpha_words = [word for word in words if any(char.isalpha() for char in word)]
    if not alpha_words:
        return False
    titled = sum(1 for word in alpha_words if word[:1].isupper())
    return titled >= max(1, len(alpha_words) - 1)


def _extractive_candidates(question: str, evidence: list[RetrievedEvidence], limit: int = 2) -> list[str]:
    question_tokens = set(question.lower().split())
    lower_question = normalize_whitespace(question).lower()
    definitional_subject = ""
    for prefix in ("what is ", "what are ", "define "):
        if lower_question.startswith(prefix):
            definitional_subject = lower_question[len(prefix) :].strip(" ?.")
            break
    scored: list[tuple[float, str]] = []
    for item in evidence[:4]:
        for sentence in item.text.replace("!", ".").replace("?", ".").split("."):
            sentence = strip_markup(sentence)
            if not sentence:
                continue
            if _looks_like_heading(sentence):
                continue
            tokens = set(sentence.lower().split())
            overlap = len(tokens & question_tokens) / max(1, len(question_tokens))
            score = overlap + item.rerank_score * 0.3
            lower_sentence = sentence.lower()
            if definitional_subject:
                definitional_patterns = [
                    f"{definitional_subject} is",
                    f"{definitional_subject} are",
                    f"{definitional_subject} involves",
                    f"{definitional_subject} means",
                    f"{definitional_subject} refers to",
                    f"{definitional_subject} deals with",
                    f"{definitional_subject} uses",
                    f"{definitional_subject} occurs when",
                ]
                if any(lower_sentence.startswith(pattern) for pattern in definitional_patterns):
                    score += 0.5
                elif any(pattern in lower_sentence for pattern in definitional_patterns):
                    score += 0.25
                if lower_sentence.startswith("unlike "):
                    score -= 0.3
            scored.append((score, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [sentence for _, sentence in scored[:limit]]


def _looks_like_missing_evidence_answer(text: str) -> bool:
    lowered = strip_markup(text).lower()
    patterns = [
        "the evidence does not",
        "the provided evidence does not",
        "cannot answer from these sources",
        "does not define",
        "does not provide",
        "does not state",
        "insufficient evidence",
    ]
    return any(pattern in lowered for pattern in patterns)


def _extract_question_subject(question: str) -> str:
    lowered = normalize_whitespace(question).strip().lower()
    patterns = [
        r"^what is (?:a |an |the )?(.+?)(?:\?|$)",
        r"^what are (?:the )?(.+?)(?:\?|$)",
        r"^define (?:the )?(.+?)(?:\?|$)",
    ]
    for pattern in patterns:
        match = re.match(pattern, lowered)
        if match:
            subject = match.group(1).strip()
            subject = re.sub(r"\band how .+$", "", subject).strip()
            return subject.strip(" ?.")
    return ""


def _subject_queries(question: str) -> list[str]:
    subject = _extract_question_subject(question)
    if not subject:
        return []
    queries = [subject]
    core = re.sub(r"\b(in|for|of|with)\b.+$", "", subject).strip()
    if core and core not in queries:
        queries.append(core)
    aliases = {
        "precision in machine learning": "precision",
        "normalization in machine learning": "normalization",
        "what is the ml pipeline": "machine learning pipeline",
        "ml pipeline": "machine learning pipeline",
        "ridge regression": "ridge",
    }
    for key, value in aliases.items():
        if subject == key and value not in queries:
            queries.append(value)
    return queries


def _merge_term_query_results(question: str, primary: list[RetrievedEvidence], extra: list[RetrievedEvidence]) -> list[RetrievedEvidence]:
    merged: dict[str, RetrievedEvidence] = {item.chunk_id: item for item in primary}
    subject_queries = [query.lower() for query in _subject_queries(question)]
    for item in extra:
        existing = merged.get(item.chunk_id)
        candidate = item
        if existing is not None:
            boosted = max(existing.rerank_score, item.rerank_score)
            if subject_queries and any(query in strip_markup(item.text).lower() for query in subject_queries):
                boosted = min(1.0, boosted + 0.12)
            existing.rerank_score = max(existing.rerank_score, boosted)
            existing.fused_score = max(existing.fused_score, item.fused_score)
            existing.lexical_score = max(existing.lexical_score, item.lexical_score)
            existing.dense_score = max(existing.dense_score, item.dense_score)
        else:
            if subject_queries and any(query in strip_markup(item.text).lower() for query in subject_queries):
                candidate = RetrievedEvidence(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    source_path=item.source_path,
                    location=item.location,
                    fused_score=item.fused_score,
                    rerank_score=min(1.0, item.rerank_score + 0.12),
                    lexical_score=item.lexical_score,
                    dense_score=item.dense_score,
                    reranker_used=item.reranker_used,
                )
            merged[candidate.chunk_id] = candidate
    results = list(merged.values())
    results.sort(key=lambda item: item.rerank_score, reverse=True)
    return results


def _is_definition_or_list_question(question: str) -> bool:
    lowered = normalize_whitespace(question).lower()
    return lowered.startswith("what is ") or lowered.startswith("what are ") or lowered.startswith("define ")


def _is_list_question(question: str) -> bool:
    lowered = normalize_whitespace(question).lower()
    return lowered.startswith("what are ") or "main types" in lowered or "types of" in lowered


def _candidate_matches_subject(candidate: str, subject: str) -> bool:
    lowered_candidate = strip_markup(candidate).lower()
    subject_queries = [query.lower() for query in _subject_queries(f"What is {subject}?")] or [subject.lower()]
    return any(query and query in lowered_candidate for query in subject_queries)


def _candidate_looks_like_definition(candidate: str, subject: str) -> bool:
    lowered_candidate = strip_markup(candidate).lower()
    subject_queries = [query.lower() for query in _subject_queries(f"What is {subject}?")] or [subject.lower()]
    patterns: list[str] = []
    for query in subject_queries:
        patterns.extend(
            [
                f"{query}:",
                f"{query} is",
                f"{query} are",
                f"{query} refers to",
                f"{query} means",
                f"{query} involves",
                f"{query} uses",
                f"{query} occurs when",
            ]
        )
    return any(pattern in lowered_candidate for pattern in patterns)


def _is_generic_chunk(question: str, text: str) -> bool:
    lowered_text = strip_markup(text).lower()
    lowered_question = normalize_whitespace(question).lower()
    generic_markers = [
        "interpretability research",
        "feature engineering",
        "hyperparameter optimization",
        "artificial neural networks",
        "machine learning (ml) is a subset of artificial intelligence",
    ]
    if any(marker in lowered_text for marker in generic_markers):
        subject = _extract_question_subject(question)
        if subject and subject not in lowered_text:
            return True
        if "what is" in lowered_question or "define " in lowered_question:
            return True
    return False


def _penalize_generic_chunks(question: str, evidence: list[RetrievedEvidence]) -> tuple[list[RetrievedEvidence], bool]:
    if not evidence:
        return evidence, False
    penalized: list[RetrievedEvidence] = []
    applied = False
    for item in evidence:
        if _is_generic_chunk(question, item.text):
            applied = True
            penalized.append(
                RetrievedEvidence(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    source_path=item.source_path,
                    location=item.location,
                    fused_score=item.fused_score,
                    rerank_score=max(0.0, item.rerank_score - 0.18),
                    lexical_score=item.lexical_score,
                    dense_score=item.dense_score,
                    reranker_used=item.reranker_used,
                )
            )
        else:
            penalized.append(item)
    penalized.sort(key=lambda candidate: candidate.rerank_score, reverse=True)
    return penalized, applied


def _should_expand_definition_context(question: str, evidence: list[RetrievedEvidence]) -> bool:
    if not evidence or not _is_definition_or_list_question(question):
        return False
    top = strip_markup(evidence[0].text)
    if _looks_like_heading(top):
        return True
    lowered = normalize_whitespace(question).lower()
    if (" and how " in lowered or "difference between" in lowered) and len(evidence) < 4:
        return True
    return _is_list_question(question)


def _assess_weak_evidence(
    question: QuestionItem,
    evidence: list[RetrievedEvidence],
    evidence_meta: dict[str, object] | None = None,
) -> tuple[bool, list[str], float]:
    meta = evidence_meta or {}
    reasons: list[str] = []
    if question.detected_type == "multiple_choice":
        return False, reasons, 0.0
    if not evidence:
        return True, ["no_evidence"], 4.0

    top = evidence[0]
    top_score = float(top.rerank_score)
    second_score = float(evidence[1].rerank_score) if len(evidence) > 1 else 0.0
    gap = top_score - second_score
    overlap = _token_overlap(question.raw_text, top.text)
    subject = _extract_question_subject(question.raw_text)
    exact_term_match = bool(meta.get("exact_term_match_found"))
    top_contains_subject = bool(subject) and subject.lower() in strip_markup(top.text).lower()

    if _is_definition_or_list_question(question.raw_text) and subject and not exact_term_match:
        reasons.append("no_exact_subject_match")
    if top_score < 0.22:
        reasons.append("low_top_rerank")
    if overlap < 0.12:
        reasons.append("low_question_overlap")
    if gap < 0.02:
        reasons.append("ambiguous_top_hit")
    if subject and not top_contains_subject and overlap < 0.18:
        reasons.append("top_hit_missing_subject")
    if _looks_like_heading(strip_markup(top.text)) and overlap < 0.2:
        reasons.append("heading_like_top_hit")
    if _is_generic_chunk(question.raw_text, top.text):
        reasons.append("generic_top_hit")
    if question.detected_type == "long_answer" and top_score < 0.3 and overlap < 0.15:
        reasons.append("weak_long_answer_context")
    weights = {
        "no_evidence": 4.0,
        "no_exact_subject_match": 2.0,
        "low_top_rerank": 1.5,
        "low_question_overlap": 1.5,
        "ambiguous_top_hit": 1.0,
        "top_hit_missing_subject": 1.5,
        "heading_like_top_hit": 1.0,
        "generic_top_hit": 1.8,
        "weak_long_answer_context": 1.5,
    }
    score = sum(weights.get(reason, 1.0) for reason in reasons)
    return bool(reasons), reasons, score


def _location_number(location: str) -> int | None:
    match = re.search(r"paragraph:(\d+)", location)
    if not match:
        return None
    return int(match.group(1))


def _expand_definition_context(
    question: str,
    evidence: list[RetrievedEvidence],
    chunks: list[DocumentChunk],
    max_extra_chunks: int,
) -> tuple[list[RetrievedEvidence], list[str]]:
    by_source: dict[str, dict[int, DocumentChunk]] = {}
    for chunk in chunks:
        number = _location_number(chunk.location)
        if number is None:
            continue
        by_source.setdefault(chunk.source_path, {})[number] = chunk
    expanded = list(evidence)
    seen = {item.chunk_id for item in evidence}
    expanded_from: list[str] = []
    for item in evidence[:2]:
        location_number = _location_number(item.location)
        if location_number is None:
            continue
        source_chunks = by_source.get(item.source_path, {})
        for offset in range(1, max_extra_chunks + 1):
            sibling = source_chunks.get(location_number + offset)
            if sibling is None or sibling.chunk_id in seen:
                continue
            seen.add(sibling.chunk_id)
            expanded.append(
                RetrievedEvidence(
                    chunk_id=sibling.chunk_id,
                    text=sibling.text,
                    source_path=sibling.source_path,
                    location=sibling.location,
                    fused_score=max(0.0, item.fused_score - 0.0005 * offset),
                    rerank_score=max(0.0, item.rerank_score - 0.015 * offset),
                    lexical_score=max(0.0, item.lexical_score - 0.05 * offset),
                    dense_score=item.dense_score,
                    reranker_used=item.reranker_used,
                )
            )
            expanded_from.append(sibling.location)
            if _is_list_question(question) and len(expanded_from) >= max_extra_chunks:
                break
    expanded.sort(key=lambda candidate: candidate.rerank_score, reverse=True)
    return expanded, expanded_from


def _evidence_has_exact_term_match(term: str, evidence: list[RetrievedEvidence]) -> bool:
    if not term:
        return False
    lowered_term = term.lower()
    return any(lowered_term in strip_markup(item.text).lower() for item in evidence)


def _extract_definition_or_list_answer(question: str, evidence: list[RetrievedEvidence]) -> dict[str, object] | None:
    subject = _extract_question_subject(question)
    if not subject:
        return None
    if any(token in subject for token in ["difference between", " and how "]):
        return None
    if _is_list_question(question):
        titles: list[str] = []
        used_expanded = False
        for index, item in enumerate(evidence[:6]):
            cleaned = strip_markup(item.text)
            match = re.match(r"^(Supervised Learning|Unsupervised Learning|Semi-Supervised Learning|Reinforcement Learning)\b", cleaned, flags=re.IGNORECASE)
            if match:
                title = normalize_whitespace(match.group(1))
                if title not in titles:
                    titles.append(title)
                    if index >= 1:
                        used_expanded = True
        if titles:
            return {
                "text": ", ".join(titles),
                "confidence": 0.88,
                "strategy": "list_heading_extract",
                "used_expanded_context": used_expanded,
            }
        return None
    definitional_patterns = [
        rf"(?i)\b{re.escape(subject)}\b\s+(is|are|means|refers to|involves|deals with|uses|occurs when)\s+(.+?)(?:\.|$)",
    ]
    for index, item in enumerate(evidence[:6]):
        cleaned = strip_markup(item.text)
        colon_pairs = _extract_colon_pairs(_light_strip_markup(item.text))
        for key, value in colon_pairs:
            if normalize_whitespace(key).lower() == subject:
                return {
                    "text": normalize_whitespace(value),
                    "confidence": 0.9,
                    "strategy": "term_colon_extract",
                    "used_expanded_context": index >= 1,
                }
        for pattern in definitional_patterns:
            match = re.search(pattern, cleaned)
            if match:
                return {
                    "text": normalize_whitespace(f"{subject} {match.group(1)} {match.group(2)}"),
                    "confidence": 0.84,
                    "strategy": "definition_pattern_extract",
                    "used_expanded_context": index >= 1,
                }
    return None


def _extract_colon_pairs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for segment in text.split(" - "):
        if ":" not in segment:
            continue
        key, value = segment.split(":", 1)
        key = normalize_whitespace(key)
        value = normalize_whitespace(value)
        if key and value:
            pairs.append((key, value))
    return pairs


def _light_strip_markup(text: str) -> str:
    cleaned = text.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned)
    return normalize_whitespace(cleaned)


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(normalize_whitespace(left).lower().split())
    right_tokens = set(normalize_whitespace(right).lower().split())
    if not left_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def _apply_legal_topic_boost(question_text: str, evidence: list[RetrievedEvidence]) -> tuple[list[RetrievedEvidence], bool]:
    if not evidence:
        return evidence, False
    boosted: list[RetrievedEvidence] = []
    changed = False
    subject = _extract_question_subject(question_text)
    subject_lower = subject.lower() if subject else ""
    for item in evidence:
        metadata = item.metadata or {}
        record_title = str(metadata.get("record_title") or "")
        topic_text = " ".join(
            part
            for part in [
                record_title,
                str(metadata.get("demuc_name") or ""),
                str(metadata.get("chude_name") or ""),
                str(metadata.get("source_info") or ""),
            ]
            if normalize_whitespace(part)
        )
        subject_match = 0.08 if subject_lower and subject_lower in normalize_whitespace(f"{record_title} {item.text}").lower() else 0.0
        text_overlap = _token_overlap(question_text, item.text)
        title_overlap = _token_overlap(question_text, record_title)
        topic_overlap = _token_overlap(question_text, topic_text)
        adjusted = clamp(item.rerank_score + 0.22 * text_overlap + 0.18 * title_overlap + 0.10 * topic_overlap + subject_match, 0.0, 1.0)
        if abs(adjusted - item.rerank_score) > 1e-6:
            changed = True
        boosted.append(replace(item, rerank_score=adjusted))
    boosted.sort(key=lambda item: item.rerank_score, reverse=True)
    return boosted, changed


def _score_mcq_options(question: str, options: list[str], evidence: list[RetrievedEvidence]) -> list[tuple[str, float]]:
    evidence_text = " ".join(item.text for item in evidence[:3])
    metadata_text = " ".join(
        normalize_whitespace(
            " ".join(
                part
                for part in [
                    str((item.metadata or {}).get("record_title") or ""),
                    str((item.metadata or {}).get("demuc_name") or ""),
                    str((item.metadata or {}).get("chude_name") or ""),
                ]
                if part
            )
        )
        for item in evidence[:3]
    )
    scores: list[tuple[str, float]] = []
    for option in options:
        score = (
            0.45 * _token_overlap(question + " " + option, evidence_text)
            + 0.35 * _token_overlap(option, evidence_text)
            + 0.20 * _token_overlap(option, metadata_text)
        )
        scores.append((option, score))
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def _mcq_ambiguity_score(question: QuestionItem, evidence: list[RetrievedEvidence]) -> float:
    options = question.options or []
    scores = _score_mcq_options(question.raw_text, options, evidence) if options else []
    if not scores:
        return 1.0
    best_score = scores[0][1]
    second_score = scores[1][1] if len(scores) > 1 else 0.0
    margin = best_score - second_score
    top_rerank = evidence[0].rerank_score if evidence else 0.0
    overlap = _token_overlap(question.raw_text, evidence[0].text) if evidence else 0.0
    return (1.0 - best_score) + (0.5 - margin) + (0.5 - top_rerank) + (0.4 - overlap)


def _select_fast_mcq_option(question: str, options: list[str], evidence: list[RetrievedEvidence]) -> str | None:
    best_option, _, _ = _select_fast_mcq_option_with_metrics(question, options, evidence, 0.42, 0.12)
    return best_option


def _select_fast_mcq_option_with_metrics(
    question: str,
    options: list[str],
    evidence: list[RetrievedEvidence],
    accept_threshold: float,
    margin_threshold: float,
) -> tuple[str | None, float, float]:
    scores = _score_mcq_options(question, options, evidence)
    if not scores:
        return None, 0.0, 0.0
    best_option, best_score = scores[0]
    second_score = scores[1][1] if len(scores) > 1 else 0.0
    margin = best_score - second_score
    if best_score >= accept_threshold and margin >= margin_threshold:
        return best_option, margin, best_score
    return None, margin, best_score


def _option_label_from_options(answer_text: str, options: list[str]) -> str:
    if answer_text in options:
        return chr(65 + options.index(answer_text))
    return ""


def _mcq_batch_payload(item: MCQBatchItem) -> dict:
    return {
        "question_id": item.assignment.question.question_id,
        "question_text": item.assignment.question.raw_text,
        "options": item.assignment.question.options or [],
        "evidence": _mcq_evidence_pocket(item.evidence),
        "assigned_provider": item.assignment.assigned_provider,
    }


def _mcq_evidence_pocket(evidence: list[RetrievedEvidence], max_items: int = 2, max_sentences: int = 4) -> list[str]:
    pocket: list[str] = []
    for item in evidence[:max_items]:
        for sentence in item.text.replace("!", ".").replace("?", ".").split("."):
            sentence = normalize_whitespace(sentence)
            if sentence:
                pocket.append(sentence)
            if len(pocket) >= max_sentences:
                return pocket
    return pocket


def _env_list(name: str, default: list[str]) -> list[str]:
    import os

    raw = os.getenv(name)
    if not raw:
        return default
    return [part.strip() for part in raw.split(",") if part.strip()]


def _apply_retrieval_preset(config: AppConfig) -> None:
    from .config import RETRIEVAL_PRESETS

    preset = RETRIEVAL_PRESETS.get(config.retrieval.retrieval_preset)
    if not preset:
        return
    config.retrieval.top_k_lexical = int(preset["top_k_lexical"])
    config.retrieval.top_k_dense = int(preset["top_k_dense"])
    config.retrieval.top_k_fused = int(preset["top_k_fused"])
    config.retrieval.top_k_reranked = int(preset["top_k_reranked"])
