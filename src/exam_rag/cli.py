from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .pipeline import ExamRAGPipeline
from .providers import build_provider_manager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exam-rag",
        description="Exam-time RAG pipeline. Select chunking strategy with RAG_CHUNKING_STRATEGY for per-strategy benchmarking.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Parse and index an exam folder")
    ingest.add_argument("exam_dir", type=Path)

    answer = subparsers.add_parser("answer", help="Answer all questions for an exam folder")
    answer.add_argument("exam_dir", type=Path)
    answer.add_argument("--questions", required=True, type=Path)
    answer.add_argument("--out", required=True, type=Path)

    benchmark = subparsers.add_parser("benchmark", help="Benchmark multiple retrieval/rerank/chunking configurations")
    benchmark.add_argument("exam_dir", type=Path)
    benchmark.add_argument("--questions", required=True, type=Path)
    benchmark.add_argument("--out-dir", required=True, type=Path)

    subparsers.add_parser("health", help="Check provider connectivity, API keys, and model reachability")

    review = subparsers.add_parser("review", help="Inspect a completed run directory")
    review.add_argument("run_dir", type=Path)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config()
    provider_manager = build_provider_manager(config)
    pipeline = ExamRAGPipeline(config, provider_manager)

    if args.command == "ingest":
        summary = pipeline.ingest(args.exam_dir)
    elif args.command == "answer":
        summary = pipeline.answer(args.exam_dir, args.questions, args.out)
    elif args.command == "benchmark":
        summary = pipeline.benchmark(args.exam_dir, args.questions, args.out_dir)
    elif args.command == "health":
        summary = provider_manager.health_check()
    elif args.command == "review":
        summary = pipeline.review(args.run_dir)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
