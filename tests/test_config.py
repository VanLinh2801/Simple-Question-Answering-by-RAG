from __future__ import annotations

from pathlib import Path

from exam_rag.config import load_config


def test_load_config_bootstraps_env_from_dotenv(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_PROVIDER_1_NAME=openai",
                "RAG_PROVIDER_1_TYPE=openai",
                "RAG_PROVIDER_1_API_KEY=test-key",
                "RAG_PROVIDER_1_CHAT_MODEL=gpt-5-mini",
                "RAG_PROVIDER_1_BASE_URL=https://api.openai.com/v1",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_PROVIDER_1_NAME",
        "RAG_PROVIDER_1_TYPE",
        "RAG_PROVIDER_1_API_KEY",
        "RAG_PROVIDER_1_CHAT_MODEL",
        "RAG_PROVIDER_1_BASE_URL",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert len(config.providers) == 1
    assert config.providers[0].name == "openai"
    assert config.providers[0].api_key == "test-key"


def test_load_config_reads_max_concurrent_questions_from_dotenv(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("RAG_MAX_CONCURRENT_QUESTIONS=6\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_MAX_CONCURRENT_QUESTIONS", raising=False)

    config = load_config()

    assert config.max_concurrent_questions == 6


def test_load_config_reads_answer_mode_from_dotenv(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("RAG_ANSWER_MODE=freeform\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_ANSWER_MODE", raising=False)

    config = load_config()

    assert config.answer_mode == "freeform"


def test_load_config_reads_hard_answer_mode_and_term_query_expansion(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_ANSWER_MODE=grounded",
                "RAG_HARD_QUESTION_ANSWER_MODE=freeform",
                "RAG_TERM_QUERY_EXPANSION=false",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in ["RAG_ANSWER_MODE", "RAG_HARD_QUESTION_ANSWER_MODE", "RAG_TERM_QUERY_EXPANSION"]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.answer_mode == "grounded"
    assert config.hard_question_answer_mode == "freeform"
    assert config.term_query_expansion is False


def test_load_config_reads_balanced_speed_flags_from_dotenv(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_QUERY_RETRIEVAL_MODE=adaptive",
                "RAG_VERIFICATION_POLICY=hard_only",
                "RAG_EASY_QUESTION_POLICY=extractive_first",
                "RAG_MCQ_FAST_PATH=false",
                "RAG_LONG_ANSWER_VERIFY=false",
                "RAG_VERIFY_MAX_CONCURRENCY=3",
                "RAG_QUERY_EMBED_CACHE=false",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_QUERY_RETRIEVAL_MODE",
        "RAG_VERIFICATION_POLICY",
        "RAG_EASY_QUESTION_POLICY",
        "RAG_MCQ_FAST_PATH",
        "RAG_LONG_ANSWER_VERIFY",
        "RAG_VERIFY_MAX_CONCURRENCY",
        "RAG_QUERY_EMBED_CACHE",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.retrieval.query_retrieval_mode == "adaptive"
    assert config.verification_policy == "hard_only"
    assert config.easy_question_policy == "extractive_first"
    assert config.mcq_fast_path is False
    assert config.long_answer_verify is False
    assert config.verify_max_concurrency == 3
    assert config.query_embed_cache is False


def test_load_config_reads_fast_mcq_flags_from_dotenv(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_FAST_MCQ_MODE=true",
                "RAG_MCQ_BATCH_SIZE=12",
                "RAG_MCQ_QUERY_RETRIEVAL_MODE=adaptive",
                "RAG_MCQ_FAST_POLICY=batch_provider",
                "RAG_MCQ_LOCAL_ACCEPT_THRESHOLD=0.5",
                "RAG_MCQ_MARGIN_THRESHOLD=0.2",
                "RAG_MCQ_OUTPUT_FORMAT=label",
                "RAG_MCQ_VERIFICATION_POLICY=never",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_FAST_MCQ_MODE",
        "RAG_MCQ_BATCH_SIZE",
        "RAG_MCQ_QUERY_RETRIEVAL_MODE",
        "RAG_MCQ_FAST_POLICY",
        "RAG_MCQ_LOCAL_ACCEPT_THRESHOLD",
        "RAG_MCQ_MARGIN_THRESHOLD",
        "RAG_MCQ_OUTPUT_FORMAT",
        "RAG_MCQ_VERIFICATION_POLICY",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.fast_mcq_mode is True
    assert config.mcq_batch_size == 12
    assert config.mcq_query_retrieval_mode == "adaptive"
    assert config.mcq_fast_policy == "batch_provider"
    assert config.mcq_local_accept_threshold == 0.5
    assert config.mcq_margin_threshold == 0.2
    assert config.mcq_output_format == "label"
    assert config.mcq_verification_policy == "never"


def test_load_config_reads_mcq_speed_mode_v2_flags_from_dotenv(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_MCQ_SPEED_MODE_V2=true",
                "RAG_MCQ_PRIMARY_PROVIDER=openai",
                "RAG_MCQ_FALLBACK_PROVIDERS=grok,deepseek",
                "RAG_MCQ_MAX_BATCH_SPLITS=5",
                "RAG_MCQ_BATCH_TIMEOUT_SECONDS=15",
                "RAG_MCQ_FORCE_LOCAL_FOR_SHORT=true",
                "RAG_MCQ_HARD_RATIO_CAP=0.4",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_MCQ_SPEED_MODE_V2",
        "RAG_MCQ_PRIMARY_PROVIDER",
        "RAG_MCQ_FALLBACK_PROVIDERS",
        "RAG_MCQ_MAX_BATCH_SPLITS",
        "RAG_MCQ_BATCH_TIMEOUT_SECONDS",
        "RAG_MCQ_FORCE_LOCAL_FOR_SHORT",
        "RAG_MCQ_HARD_RATIO_CAP",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.mcq_speed_mode_v2 is True
    assert config.mcq_primary_provider == "openai"
    assert config.mcq_fallback_providers == ["grok", "deepseek"]
    assert config.mcq_max_batch_splits == 5
    assert config.mcq_batch_timeout_seconds == 15.0
    assert config.mcq_force_local_for_short is True
    assert config.mcq_hard_ratio_cap == 0.4


def test_load_config_reads_provider_dispatch_and_difficulty_preferences(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_PROVIDER_1_NAME=grok_fast",
                "RAG_PROVIDER_1_API_KEY=test",
                "RAG_PROVIDER_1_CHAT_MODEL=grok-fast",
                "RAG_PROVIDER_1_DISPATCH_ENABLED=true",
                "RAG_PROVIDER_2_NAME=grok_hard",
                "RAG_PROVIDER_2_API_KEY=test",
                "RAG_PROVIDER_2_CHAT_MODEL=grok-hard",
                "RAG_PROVIDER_2_DISPATCH_ENABLED=false",
                "RAG_EASY_PREFERRED_PROVIDERS=grok_fast,openai",
                "RAG_HARD_PREFERRED_PROVIDERS=grok_hard,openai",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_PROVIDER_1_NAME",
        "RAG_PROVIDER_1_API_KEY",
        "RAG_PROVIDER_1_CHAT_MODEL",
        "RAG_PROVIDER_1_DISPATCH_ENABLED",
        "RAG_PROVIDER_2_NAME",
        "RAG_PROVIDER_2_API_KEY",
        "RAG_PROVIDER_2_CHAT_MODEL",
        "RAG_PROVIDER_2_DISPATCH_ENABLED",
        "RAG_EASY_PREFERRED_PROVIDERS",
        "RAG_HARD_PREFERRED_PROVIDERS",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert len(config.providers) == 2
    assert config.providers[0].dispatch_enabled is True
    assert config.providers[1].dispatch_enabled is False
    assert config.easy_preferred_providers == ["grok_fast", "openai"]
    assert config.hard_preferred_providers == ["grok_hard", "openai"]


def test_load_config_reads_definition_guard_flags(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_DEFINITION_EXTRACTOR=false",
                "RAG_CONTEXT_EXPANSION_FOR_DEFINITIONS=false",
                "RAG_MISSING_EVIDENCE_GUARD=false",
                "RAG_MAX_CONTEXT_EXPANSION_CHUNKS=6",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_DEFINITION_EXTRACTOR",
        "RAG_CONTEXT_EXPANSION_FOR_DEFINITIONS",
        "RAG_MISSING_EVIDENCE_GUARD",
        "RAG_MAX_CONTEXT_EXPANSION_CHUNKS",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.definition_extractor is False
    assert config.context_expansion_for_definitions is False
    assert config.missing_evidence_guard is False
    assert config.max_context_expansion_chunks == 6


def test_load_config_reads_parser_flags(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_PDF_PARSER_BACKEND=pypdf",
                "RAG_PDF_PARSER_FALLBACK=false",
                "RAG_DOCX_PARSE_TABLES=false",
                "RAG_DOCX_PARSE_HEADINGS=false",
                "RAG_DOCX_PARSE_LISTS=false",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_PDF_PARSER_BACKEND",
        "RAG_PDF_PARSER_FALLBACK",
        "RAG_DOCX_PARSE_TABLES",
        "RAG_DOCX_PARSE_HEADINGS",
        "RAG_DOCX_PARSE_LISTS",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.pdf_parser_backend == "pypdf"
    assert config.pdf_parser_fallback is False
    assert config.docx_parse_tables is False
    assert config.docx_parse_headings is False
    assert config.docx_parse_lists is False


def test_load_config_reads_extractive_guard_flags(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_EXTRACTIVE_REQUIRE_SUBJECT_MATCH=false",
                "RAG_GENERIC_CHUNK_PENALTY=false",
                "RAG_FORCE_PROVIDER_FOR_WEAK_DEFINITIONS=false",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_EXTRACTIVE_REQUIRE_SUBJECT_MATCH",
        "RAG_GENERIC_CHUNK_PENALTY",
        "RAG_FORCE_PROVIDER_FOR_WEAK_DEFINITIONS",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.extractive_require_subject_match is False
    assert config.generic_chunk_penalty is False
    assert config.force_provider_for_weak_definitions is False


def test_load_config_reads_legal_mcq_flags(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "RAG_LEGAL_MCQ_MODE=true",
                "RAG_LEGAL_CONTEXT_EXPANSION=false",
                "RAG_OPTION_SCORING_ONLY=true",
                "RAG_LEGAL_TOPIC_BOOST=false",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in [
        "RAG_LEGAL_MCQ_MODE",
        "RAG_LEGAL_CONTEXT_EXPANSION",
        "RAG_OPTION_SCORING_ONLY",
        "RAG_LEGAL_TOPIC_BOOST",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = load_config()

    assert config.legal_mcq_mode is True
    assert config.legal_context_expansion is False
    assert config.option_scoring_only is True
    assert config.legal_topic_boost is False
