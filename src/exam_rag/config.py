from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ProviderConfig:
    name: str
    provider_type: str = "openai"
    api_key: str | None = None
    chat_model: str | None = None
    embedding_model: str | None = None
    base_url: str | None = None
    organization: str | None = None
    timeout_seconds: float = 60.0
    max_concurrency: int = 1
    dispatch_enabled: bool = True


@dataclass(slots=True)
class RetrievalConfig:
    retrieval_preset: str = "balanced"
    embedding_strategy: str = "auto"
    reranker_strategy: str = "heuristic"
    query_retrieval_mode: str = "adaptive"
    top_k_lexical: int = 10
    top_k_dense: int = 10
    top_k_fused: int = 12
    top_k_reranked: int = 6
    embedding_dimension: int = 384
    low_confidence_threshold: float = 0.58
    review_max_items: int = 25
    use_provider_embeddings: bool = False


RETRIEVAL_PRESETS: dict[str, dict[str, int | str]] = {
    "fast": {"top_k_lexical": 6, "top_k_dense": 6, "top_k_fused": 8, "top_k_reranked": 4, "reranker_strategy": "heuristic"},
    "balanced": {"top_k_lexical": 10, "top_k_dense": 10, "top_k_fused": 12, "top_k_reranked": 6, "reranker_strategy": "heuristic"},
    "high_accuracy": {"top_k_lexical": 14, "top_k_dense": 14, "top_k_fused": 18, "top_k_reranked": 8, "reranker_strategy": "provider"},
}


@dataclass(slots=True)
class ChunkingConfig:
    strategy: str = "word_window"
    max_chunk_words: int = 220
    min_chunk_words: int = 40
    overlap_words: int = 40
    sentence_overlap: int = 1


@dataclass(slots=True)
class AppConfig:
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    providers: list[ProviderConfig] = field(default_factory=list)
    work_dir_name: str = ".exam_rag"
    max_concurrent_questions: int = 4
    provider_dispatch_strategy: str = "round_robin"
    easy_preferred_providers: list[str] = field(default_factory=list)
    hard_preferred_providers: list[str] = field(default_factory=list)
    answer_mode: str = "grounded"
    hard_question_answer_mode: str | None = None
    verification_policy: str = "hard_only"
    easy_question_policy: str = "extractive_first"
    mcq_fast_path: bool = True
    fast_mcq_mode: bool = False
    mcq_batch_size: int = 8
    mcq_query_retrieval_mode: str = "adaptive"
    mcq_fast_policy: str = "batch_provider"
    mcq_local_accept_threshold: float = 0.42
    mcq_margin_threshold: float = 0.12
    mcq_output_format: str = "text"
    mcq_verification_policy: str = "ambiguous_only"
    legal_mcq_mode: bool = False
    legal_context_expansion: bool = True
    option_scoring_only: bool = False
    legal_topic_boost: bool = True
    mcq_speed_mode_v2: bool = False
    mcq_primary_provider: str | None = None
    mcq_fallback_providers: list[str] = field(default_factory=list)
    mcq_max_batch_splits: int = 3
    mcq_batch_timeout_seconds: float = 60.0
    mcq_force_local_for_short: bool = False
    mcq_hard_ratio_cap: float = 1.0
    definition_extractor: bool = True
    context_expansion_for_definitions: bool = True
    missing_evidence_guard: bool = True
    max_context_expansion_chunks: int = 4
    term_query_expansion: bool = True
    extractive_require_subject_match: bool = True
    generic_chunk_penalty: bool = True
    force_provider_for_weak_definitions: bool = True
    pdf_parser_backend: str = "pymupdf"
    pdf_parser_fallback: bool = True
    docx_parse_tables: bool = True
    docx_parse_headings: bool = True
    docx_parse_lists: bool = True
    knowledge_fallback_budget_ratio: float = 0.12
    knowledge_fallback_min_score: float = 2.5
    long_answer_verify: bool = True
    verify_max_concurrency: int = 2
    query_embed_cache: bool = True
    output_language_override: str | None = None
    strict_provider_mode: bool = False
    enable_heuristic_provider: bool = True

    def work_dir_for(self, exam_dir: Path) -> Path:
        return exam_dir / self.work_dir_name


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return raw.strip() if raw else default


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or os.getenv(key) is not None:
            continue
        value = value.strip()
        if len(value) >= 2 and ((value[0] == value[-1]) and value[0] in {"'", '"'}):
            value = value[1:-1]
        os.environ[key] = value


def _bootstrap_env() -> None:
    cwd = Path.cwd()
    candidates = [
        cwd / ".env",
        cwd.parent / ".env",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        _load_dotenv(candidate)


def load_config() -> AppConfig:
    _bootstrap_env()
    retrieval_preset = _env_str("RAG_RETRIEVAL_PRESET", "balanced")
    preset = RETRIEVAL_PRESETS.get(retrieval_preset, RETRIEVAL_PRESETS["balanced"])
    retrieval = RetrievalConfig(
        retrieval_preset=retrieval_preset,
        embedding_strategy=_env_str("RAG_EMBEDDING_STRATEGY", "auto"),
        reranker_strategy=_env_str("RAG_RERANKER_STRATEGY", str(preset["reranker_strategy"])),
        query_retrieval_mode=_env_str("RAG_QUERY_RETRIEVAL_MODE", "adaptive"),
        top_k_lexical=_env_int("RAG_TOP_K_LEXICAL", int(preset["top_k_lexical"])),
        top_k_dense=_env_int("RAG_TOP_K_DENSE", int(preset["top_k_dense"])),
        top_k_fused=_env_int("RAG_TOP_K_FUSED", int(preset["top_k_fused"])),
        top_k_reranked=_env_int("RAG_TOP_K_RERANKED", int(preset["top_k_reranked"])),
        embedding_dimension=_env_int("RAG_EMBED_DIM", 384),
        low_confidence_threshold=_env_float("RAG_LOW_CONFIDENCE_THRESHOLD", 0.58),
        review_max_items=_env_int("RAG_REVIEW_MAX_ITEMS", 25),
        use_provider_embeddings=_env_flag("RAG_USE_PROVIDER_EMBEDDINGS", False),
    )
    chunking = ChunkingConfig(
        strategy=os.getenv("RAG_CHUNKING_STRATEGY", "word_window"),
        max_chunk_words=_env_int("RAG_MAX_CHUNK_WORDS", _env_int("RAG_CHUNK_SIZE_WORDS", 220)),
        min_chunk_words=_env_int("RAG_MIN_CHUNK_WORDS", 40),
        overlap_words=_env_int("RAG_CHUNK_OVERLAP_WORDS", 40),
        sentence_overlap=_env_int("RAG_SENTENCE_OVERLAP", 1),
    )
    providers: list[ProviderConfig] = []
    for idx in range(1, 6):
        prefix = f"RAG_PROVIDER_{idx}_"
        name = os.getenv(prefix + "NAME")
        if not name:
            continue
        providers.append(
            ProviderConfig(
                name=name,
                provider_type=os.getenv(prefix + "TYPE", "openai"),
                api_key=os.getenv(prefix + "API_KEY"),
                chat_model=os.getenv(prefix + "CHAT_MODEL"),
                embedding_model=os.getenv(prefix + "EMBEDDING_MODEL"),
                base_url=os.getenv(prefix + "BASE_URL"),
                organization=os.getenv(prefix + "ORGANIZATION"),
                timeout_seconds=_env_float(prefix + "TIMEOUT_SECONDS", 60.0),
                max_concurrency=_env_int(prefix + "MAX_CONCURRENCY", 1),
                dispatch_enabled=_env_flag(prefix + "DISPATCH_ENABLED", True),
            )
        )
    return AppConfig(
        retrieval=retrieval,
        chunking=chunking,
        providers=providers,
        work_dir_name=os.getenv("RAG_WORK_DIR", ".exam_rag"),
        max_concurrent_questions=_env_int("RAG_MAX_CONCURRENT_QUESTIONS", 4),
        provider_dispatch_strategy=_env_str("RAG_PROVIDER_DISPATCH_STRATEGY", "round_robin"),
        easy_preferred_providers=[part.strip() for part in os.getenv("RAG_EASY_PREFERRED_PROVIDERS", "").split(",") if part.strip()],
        hard_preferred_providers=[part.strip() for part in os.getenv("RAG_HARD_PREFERRED_PROVIDERS", "").split(",") if part.strip()],
        answer_mode=_env_str("RAG_ANSWER_MODE", "grounded"),
        hard_question_answer_mode=os.getenv("RAG_HARD_QUESTION_ANSWER_MODE"),
        verification_policy=_env_str("RAG_VERIFICATION_POLICY", "hard_only"),
        easy_question_policy=_env_str("RAG_EASY_QUESTION_POLICY", "extractive_first"),
        mcq_fast_path=_env_flag("RAG_MCQ_FAST_PATH", True),
        fast_mcq_mode=_env_flag("RAG_FAST_MCQ_MODE", False),
        mcq_batch_size=_env_int("RAG_MCQ_BATCH_SIZE", 8),
        mcq_query_retrieval_mode=_env_str("RAG_MCQ_QUERY_RETRIEVAL_MODE", "adaptive"),
        mcq_fast_policy=_env_str("RAG_MCQ_FAST_POLICY", "batch_provider"),
        mcq_local_accept_threshold=_env_float("RAG_MCQ_LOCAL_ACCEPT_THRESHOLD", 0.42),
        mcq_margin_threshold=_env_float("RAG_MCQ_MARGIN_THRESHOLD", 0.12),
        mcq_output_format=_env_str("RAG_MCQ_OUTPUT_FORMAT", "text"),
        mcq_verification_policy=_env_str("RAG_MCQ_VERIFICATION_POLICY", "ambiguous_only"),
        legal_mcq_mode=_env_flag("RAG_LEGAL_MCQ_MODE", False),
        legal_context_expansion=_env_flag("RAG_LEGAL_CONTEXT_EXPANSION", True),
        option_scoring_only=_env_flag("RAG_OPTION_SCORING_ONLY", False),
        legal_topic_boost=_env_flag("RAG_LEGAL_TOPIC_BOOST", True),
        mcq_speed_mode_v2=_env_flag("RAG_MCQ_SPEED_MODE_V2", False),
        mcq_primary_provider=os.getenv("RAG_MCQ_PRIMARY_PROVIDER"),
        mcq_fallback_providers=[part.strip() for part in os.getenv("RAG_MCQ_FALLBACK_PROVIDERS", "").split(",") if part.strip()],
        mcq_max_batch_splits=_env_int("RAG_MCQ_MAX_BATCH_SPLITS", 3),
        mcq_batch_timeout_seconds=_env_float("RAG_MCQ_BATCH_TIMEOUT_SECONDS", 60.0),
        mcq_force_local_for_short=_env_flag("RAG_MCQ_FORCE_LOCAL_FOR_SHORT", False),
        mcq_hard_ratio_cap=_env_float("RAG_MCQ_HARD_RATIO_CAP", 1.0),
        definition_extractor=_env_flag("RAG_DEFINITION_EXTRACTOR", True),
        context_expansion_for_definitions=_env_flag("RAG_CONTEXT_EXPANSION_FOR_DEFINITIONS", True),
        missing_evidence_guard=_env_flag("RAG_MISSING_EVIDENCE_GUARD", True),
        max_context_expansion_chunks=_env_int("RAG_MAX_CONTEXT_EXPANSION_CHUNKS", 4),
        term_query_expansion=_env_flag("RAG_TERM_QUERY_EXPANSION", True),
        extractive_require_subject_match=_env_flag("RAG_EXTRACTIVE_REQUIRE_SUBJECT_MATCH", True),
        generic_chunk_penalty=_env_flag("RAG_GENERIC_CHUNK_PENALTY", True),
        force_provider_for_weak_definitions=_env_flag("RAG_FORCE_PROVIDER_FOR_WEAK_DEFINITIONS", True),
        pdf_parser_backend=_env_str("RAG_PDF_PARSER_BACKEND", "pymupdf"),
        pdf_parser_fallback=_env_flag("RAG_PDF_PARSER_FALLBACK", True),
        docx_parse_tables=_env_flag("RAG_DOCX_PARSE_TABLES", True),
        docx_parse_headings=_env_flag("RAG_DOCX_PARSE_HEADINGS", True),
        docx_parse_lists=_env_flag("RAG_DOCX_PARSE_LISTS", True),
        knowledge_fallback_budget_ratio=_env_float("RAG_KNOWLEDGE_FALLBACK_BUDGET_RATIO", 0.12),
        knowledge_fallback_min_score=_env_float("RAG_KNOWLEDGE_FALLBACK_MIN_SCORE", 2.5),
        long_answer_verify=_env_flag("RAG_LONG_ANSWER_VERIFY", True),
        verify_max_concurrency=_env_int("RAG_VERIFY_MAX_CONCURRENCY", 2),
        query_embed_cache=_env_flag("RAG_QUERY_EMBED_CACHE", True),
        output_language_override=os.getenv("RAG_OUTPUT_LANGUAGE"),
        strict_provider_mode=_env_flag("RAG_STRICT_PROVIDER_MODE", False),
        enable_heuristic_provider=_env_flag("RAG_ENABLE_HEURISTIC_PROVIDER", True),
    )
