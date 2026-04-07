# Exam RAG

`exam-rag` is a CLI-first retrieval-augmented QA pipeline designed for timed exams where you receive a folder of documents and a file of questions, then need to generate accurate answers quickly.

The tool supports:

- Mixed document ingestion from `PDF`, `DOCX`, and `TXT`
- Flexible question loading from `CSV`, `TSV`, `JSONL`, `TXT`, `DOCX`, and `PDF`
- Pluggable chunking strategies: `word_window`, `sentence_window`, `paragraph_preserving`, `heading_or_page_aware`, `hierarchical`
- Automatic question routing by language (`en` / `vi`) and type (`multiple_choice`, `short_answer`, `long_answer`)
- Hybrid retrieval with BM25-style lexical search plus dense vector search
- Provider failover for external LLM APIs
- Review artifacts for low-confidence answers before export

## Quick Start

1. Install the package in editable mode:

```bash
pip install -e .[dev]
```

If editable install is inconvenient on the exam machine, run directly from the repo root instead:

```bash
python run_exam_rag.py --help
```

2. Configure providers with environment variables if you want external API answering:

```bash
set RAG_PROVIDER_1_NAME=openai
set RAG_PROVIDER_1_TYPE=openai
set RAG_PROVIDER_1_API_KEY=...
set RAG_PROVIDER_1_CHAT_MODEL=gpt-4.1-mini
set RAG_PROVIDER_1_EMBEDDING_MODEL=text-embedding-3-small
```

Optional fallback provider:

```bash
set RAG_PROVIDER_2_NAME=openrouter
set RAG_PROVIDER_2_TYPE=openai
set RAG_PROVIDER_2_BASE_URL=https://openrouter.ai/api/v1
set RAG_PROVIDER_2_API_KEY=...
set RAG_PROVIDER_2_CHAT_MODEL=openai/gpt-4.1-mini
set RAG_PROVIDER_2_EMBEDDING_MODEL=text-embedding-3-small
```

Chunking strategy selection for benchmarking:

```bash
set RAG_CHUNKING_STRATEGY=hierarchical
set RAG_MAX_CHUNK_WORDS=220
set RAG_CHUNK_OVERLAP_WORDS=40
set RAG_SENTENCE_OVERLAP=1
```

Each strategy writes to its own index directory under `.exam_rag/index/<strategy>`, so you can re-ingest the same exam folder with different strategies without overwriting previous indexes.

Retrieval and rerank tuning:

```bash
set RAG_RETRIEVAL_PRESET=high_accuracy
set RAG_EMBEDDING_STRATEGY=auto
set RAG_RERANKER_STRATEGY=provider
```

Supported retrieval presets:

- `fast`
- `balanced`
- `high_accuracy`

3. Ingest the exam corpus:

```bash
python run_exam_rag.py ingest path\to\exam_bundle
```

4. Answer all questions:

```bash
python run_exam_rag.py answer path\to\exam_bundle --questions path\to\questions.csv --out answers.csv
```

5. Review flagged answers:

```bash
python run_exam_rag.py review path\to\exam_bundle\.exam_rag\runs\<timestamp>
```

Benchmark multiple configurations:

```bash
set RAG_BENCHMARK_CHUNKING_STRATEGIES=word_window,hierarchical
set RAG_BENCHMARK_RETRIEVAL_PRESETS=balanced,high_accuracy
set RAG_BENCHMARK_RERANKERS=heuristic,provider
python run_exam_rag.py benchmark path\to\exam_bundle --questions path\to\questions.csv --out-dir benchmarks
```

## Notes

- If no external provider is configured, the system falls back to a deterministic local heuristic provider.
- The local dense index uses deterministic hashed embeddings by default so ingestion and answering remain reproducible on CPU-only machines.
- Review artifacts are written to each run directory:
  - `answers.jsonl`
  - `submission.csv`
  - `review.csv`
  - `summary.json`
