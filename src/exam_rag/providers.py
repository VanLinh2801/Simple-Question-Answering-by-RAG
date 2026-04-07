from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
import hashlib
from typing import Any, Protocol

from openai import OpenAI

from .config import AppConfig, ProviderConfig
from .utils import clamp, dedupe_keep_order, normalize_whitespace, tokenize


_EMBED_MAX_INPUT_TOKENS_ESTIMATE = 240_000
_EMBED_MAX_BATCH_ITEMS = 256


@dataclass(slots=True)
class ProviderResponse:
    text: str
    provider_name: str
    confidence: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class InvalidConfiguredProvider:
    name: str
    provider_type: str
    base_url: str | None
    chat_model: str | None
    embedding_model: str | None
    errors: list[str]

    def _raise(self) -> None:
        raise RuntimeError("; ".join(self.errors))

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._raise()

    def answer_mcq(self, question: str, options: list[str], evidence: list[str], language: str) -> ProviderResponse:
        self._raise()

    def answer_mcq_batch(self, batch_items: list[dict[str, Any]], language: str, mode: str = "grounded") -> ProviderResponse:
        self._raise()

    def answer_short(self, question: str, evidence: list[str], language: str) -> ProviderResponse:
        self._raise()

    def answer_long(self, question: str, evidence: list[str], language: str) -> ProviderResponse:
        self._raise()

    def verify(self, question: str, answer: str, evidence: list[str], language: str) -> ProviderResponse:
        self._raise()

    def rerank(self, query: str, candidates: list[str], language: str) -> list[float]:
        self._raise()

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "provider_type": self.provider_type,
            "base_url": self.base_url,
            "chat_model": self.chat_model,
            "embedding_model": self.embedding_model,
            "chat_ok": False,
            "embedding_ok": False if self.embedding_model else None,
            "ok": False,
            "errors": self.errors,
        }


class BaseProvider(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def answer_mcq(self, question: str, options: list[str], evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        raise NotImplementedError

    def answer_mcq_batch(self, batch_items: list[dict[str, Any]], language: str, mode: str = "grounded") -> ProviderResponse:
        raise NotImplementedError

    def answer_short(self, question: str, evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        raise NotImplementedError

    def answer_long(self, question: str, evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        raise NotImplementedError

    def verify(self, question: str, answer: str, evidence: list[str], language: str) -> ProviderResponse:
        raise NotImplementedError

    def rerank(self, query: str, candidates: list[str], language: str) -> list[float]:
        raise NotImplementedError

    def health_check(self) -> dict[str, Any]:
        raise NotImplementedError


class LocalHashEmbedder:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in tokenize(text):
                bucket = hash(token) % self.dimension
                sign = -1.0 if hash(token + "_sign") % 2 else 1.0
                vector[bucket] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class LocalNgramEmbedder:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def _stable_bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % self.dimension
        sign = -1.0 if (digest[4] & 1) else 1.0
        return bucket, sign

    def _char_ngrams(self, text: str) -> list[str]:
        collapsed = re.sub(r"\s+", " ", normalize_whitespace(text).lower())
        if not collapsed:
            return []
        grams: list[str] = []
        padded = f" {collapsed} "
        for n in (3, 4, 5):
            if len(padded) < n:
                continue
            grams.extend(padded[index : index + n] for index in range(0, len(padded) - n + 1))
        return grams

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            tf: dict[str, float] = {}
            words = tokenize(text)
            for token in words:
                tf[f"w:{token}"] = tf.get(f"w:{token}", 0.0) + 1.0
            for index in range(len(words) - 1):
                bigram = f"{words[index]}_{words[index + 1]}"
                tf[f"b:{bigram}"] = tf.get(f"b:{bigram}", 0.0) + 1.25
            for gram in self._char_ngrams(text):
                tf[f"c:{gram}"] = tf.get(f"c:{gram}", 0.0) + 0.35
            for feature, value in tf.items():
                bucket, sign = self._stable_bucket(feature)
                vector[bucket] += sign * (1.0 + math.log1p(value))
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class OpenAIChatProvider:
    def __init__(self, config: ProviderConfig) -> None:
        if not config.api_key:
            raise ValueError(f"Provider {config.name} is missing API key")
        if not config.chat_model:
            raise ValueError(f"Provider {config.name} is missing chat model")
        self.name = config.name
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            organization=config.organization,
            timeout=config.timeout_seconds,
        )

    def _create_chat_completion(self, messages: list[dict[str, str]], max_output_tokens: int | None = None) -> Any:
        attempts: list[dict[str, Any]] = []

        if max_output_tokens is not None:
            attempts.append({"max_completion_tokens": max_output_tokens})
            attempts.append({"max_tokens": max_output_tokens})
        attempts.append({})

        last_error: Exception | None = None
        for extra_kwargs in attempts:
            try:
                return self.client.chat.completions.create(
                    model=self.config.chat_model,
                    messages=messages,
                    **extra_kwargs,
                )
            except Exception as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise RuntimeError("Failed to create chat completion")

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        response = self._create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        content = response.choices[0].message.content or ""
        return normalize_whitespace(content)

    def _json_chat(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raw = self._chat(system_prompt, user_prompt)
        return _parse_json_object(raw)

    def _estimate_embedding_tokens(self, text: str) -> int:
        normalized = normalize_whitespace(text)
        if not normalized:
            return 1
        # Conservative approximation to stay safely below provider token/request limits.
        return max(1, math.ceil(len(normalized) / 3))

    def _iter_embedding_batches(self, texts: list[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0
        for text in texts:
            estimated = self._estimate_embedding_tokens(text)
            if current and (len(current) >= _EMBED_MAX_BATCH_ITEMS or current_tokens + estimated > _EMBED_MAX_INPUT_TOKENS_ESTIMATE):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(text)
            current_tokens += estimated
        if current:
            batches.append(current)
        return batches

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.config.embedding_model:
            raise ValueError(f"Provider {self.name} is missing embedding model")
        vectors: list[list[float]] = []
        for batch in self._iter_embedding_batches(texts):
            response = self.client.embeddings.create(model=self.config.embedding_model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def answer_mcq(self, question: str, options: list[str], evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        option_lines = "\n".join(f"{chr(65 + index)}. {option}" for index, option in enumerate(options))
        evidence_block = "\n\n".join(f"[Evidence {index + 1}] {chunk}" for index, chunk in enumerate(evidence[:4]))
        if mode == "grounded":
            system_prompt = "Answer only from the evidence. Return JSON with keys answer, confidence, rationale. Choose exactly one option."
        elif mode == "semi_freeform":
            system_prompt = (
                "Answer the multiple-choice question primarily from the evidence. "
                "Use concise synthesis when the evidence is partial, but do not invent unsupported facts. "
                "Return JSON with keys answer, confidence, rationale."
            )
        else:
            system_prompt = "Answer the multiple-choice question using the evidence as primary support. Return JSON with keys answer, confidence, rationale."
        payload = self._json_chat(
            system_prompt,
            f"Question: {question}\n\nOptions:\n{option_lines}\n\nEvidence:\n{evidence_block}\n\nLanguage: {language}",
        )
        answer = _normalize_mcq_answer(str(payload.get("answer", "")), options)
        return ProviderResponse(
            text=answer or options[0],
            provider_name=self.name,
            confidence=clamp(float(payload.get("confidence", 0.65))),
            metadata={"rationale": payload.get("rationale", "")},
        )

    def answer_mcq_batch(self, batch_items: list[dict[str, Any]], language: str, mode: str = "grounded") -> ProviderResponse:
        if not batch_items:
            return ProviderResponse(text="batch", provider_name=self.name, confidence=0.0, metadata={"answers": []})
        item_blocks: list[str] = []
        for index, item in enumerate(batch_items, start=1):
            options = item["options"]
            evidence = item["evidence"]
            option_lines = "\n".join(f"{chr(65 + option_index)}. {option}" for option_index, option in enumerate(options))
            evidence_block = "\n\n".join(f"[Evidence {ev_index + 1}] {chunk}" for ev_index, chunk in enumerate(evidence[:3]))
            item_blocks.append(
                f"Item {index}\n"
                f"question_id: {item['question_id']}\n"
                f"question: {item['question_text']}\n"
                f"options:\n{option_lines}\n"
                f"evidence:\n{evidence_block}"
            )
        if mode == "grounded":
            system_prompt = (
                "Answer each multiple-choice question only from its own evidence pocket. "
                "Return JSON with key answers containing one item per question. "
                "Each item must include question_id, answer_label, answer_text, confidence."
            )
        elif mode == "semi_freeform":
            system_prompt = (
                "Answer each multiple-choice question primarily from its own evidence pocket. "
                "Use concise synthesis when needed, but do not invent unsupported facts or mix evidence across questions. "
                "Return JSON with key answers containing one item per question. "
                "Each item must include question_id, answer_label, answer_text, confidence."
            )
        else:
            system_prompt = (
                "Answer each multiple-choice question using its own evidence pocket as primary support. "
                "Return JSON with key answers containing one item per question. "
                "Each item must include question_id, answer_label, answer_text, confidence."
            )
        payload = self._json_chat(
            system_prompt,
            f"Language: {language}\n\n" + "\n\n".join(item_blocks),
        )
        raw_answers = payload.get("answers")
        if not isinstance(raw_answers, list) or len(raw_answers) != len(batch_items):
            raise RuntimeError("Malformed MCQ batch response")
        normalized_answers: list[dict[str, Any]] = []
        for item, raw_answer in zip(batch_items, raw_answers):
            if not isinstance(raw_answer, dict):
                raise RuntimeError("Malformed MCQ batch item")
            question_id = str(raw_answer.get("question_id", "")).strip()
            if question_id != item["question_id"]:
                raise RuntimeError("MCQ batch question_id mismatch")
            options = item["options"]
            answer_text = _normalize_mcq_answer(str(raw_answer.get("answer_text") or raw_answer.get("answer_label") or ""), options)
            if answer_text not in options:
                answer_text = _normalize_mcq_answer(str(raw_answer.get("answer_label", "")), options)
            if answer_text not in options:
                raise RuntimeError("MCQ batch answer did not map to any option")
            answer_label = _option_label_for_text(answer_text, options)
            normalized_answers.append(
                {
                    "question_id": item["question_id"],
                    "answer_label": answer_label,
                    "answer_text": answer_text,
                    "confidence": clamp(float(raw_answer.get("confidence", 0.65))),
                }
            )
        batch_confidence = sum(item["confidence"] for item in normalized_answers) / max(1, len(normalized_answers))
        return ProviderResponse(text="batch", provider_name=self.name, confidence=batch_confidence, metadata={"answers": normalized_answers})

    def answer_short(self, question: str, evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        evidence_block = "\n\n".join(f"[Evidence {index + 1}] {chunk}" for index, chunk in enumerate(evidence[:4]))
        if mode == "grounded":
            system_prompt = "Answer only from the evidence. Keep the answer concise and avoid adding unstated details. Return JSON with keys answer, confidence, rationale."
        elif mode == "semi_freeform":
            system_prompt = (
                "Answer primarily from the evidence. You may use brief synthesis when the evidence is partial, "
                "but stay conservative and do not add unsupported details. "
                "Return JSON with keys answer, confidence, rationale."
            )
        elif mode == "knowledge_fallback":
            system_prompt = (
                "Answer the question concisely using the available evidence when it is relevant, "
                "but you may rely on well-established background knowledge if the evidence is weak or incomplete. "
                "Do not mention missing evidence unless the question is genuinely ambiguous. "
                "Return JSON with keys answer, confidence, rationale."
            )
        else:
            system_prompt = "Answer the question using the evidence as primary support. A fuller explanation is allowed. Return JSON with keys answer, confidence, rationale."
        payload = self._json_chat(
            system_prompt,
            f"Question: {question}\n\nEvidence:\n{evidence_block}\n\nAnswer language: {language}",
        )
        return ProviderResponse(
            text=normalize_whitespace(str(payload.get("answer", ""))),
            provider_name=self.name,
            confidence=clamp(float(payload.get("confidence", 0.65))),
            metadata={"rationale": payload.get("rationale", "")},
        )

    def answer_long(self, question: str, evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        evidence_block = "\n\n".join(f"[Evidence {index + 1}] {chunk}" for index, chunk in enumerate(evidence[:5]))
        if mode == "grounded":
            system_prompt = "Answer only from the evidence. Write a compact exam-style answer and do not add information not supported by the evidence. Return JSON with keys answer, confidence, rationale."
        elif mode == "semi_freeform":
            system_prompt = (
                "Answer primarily from the evidence. You may connect closely related points across evidence, "
                "but keep the answer compact and do not invent unsupported facts. "
                "Return JSON with keys answer, confidence, rationale."
            )
        elif mode == "knowledge_fallback":
            system_prompt = (
                "Write a compact exam-style answer. Use the provided evidence when it is relevant, "
                "but you may rely on well-established background knowledge if the evidence is weak or incomplete. "
                "Avoid filler and do not mention missing evidence unless the question is genuinely ambiguous. "
                "Return JSON with keys answer, confidence, rationale."
            )
        else:
            system_prompt = "Answer the question using the evidence as primary support. A more complete explanation is allowed. Return JSON with keys answer, confidence, rationale."
        payload = self._json_chat(
            system_prompt,
            f"Question: {question}\n\nEvidence:\n{evidence_block}\n\nAnswer language: {language}",
        )
        return ProviderResponse(
            text=normalize_whitespace(str(payload.get("answer", ""))),
            provider_name=self.name,
            confidence=clamp(float(payload.get("confidence", 0.65))),
            metadata={"rationale": payload.get("rationale", "")},
        )

    def verify(self, question: str, answer: str, evidence: list[str], language: str) -> ProviderResponse:
        evidence_block = "\n\n".join(f"[Evidence {index + 1}] {chunk}" for index, chunk in enumerate(evidence[:5]))
        payload = self._json_chat(
            "Judge whether the answer is supported by the evidence. Return JSON with keys verdict, confidence, contradiction, rationale. Verdict must be supported, partially_supported, or unsupported.",
            f"Question: {question}\nAnswer: {answer}\nLanguage: {language}\n\nEvidence:\n{evidence_block}",
        )
        verdict = str(payload.get("verdict", "unsupported")).strip().lower()
        if verdict not in {"supported", "partially_supported", "unsupported"}:
            verdict = "unsupported"
        contradiction = bool(payload.get("contradiction", False))
        confidence = clamp(float(payload.get("confidence", 0.5)))
        if contradiction:
            confidence *= 0.6
        return ProviderResponse(
            text=verdict,
            provider_name=self.name,
            confidence=confidence,
            metadata={"contradiction": contradiction, "rationale": payload.get("rationale", "")},
        )

    def rerank(self, query: str, candidates: list[str], language: str) -> list[float]:
        candidate_block = "\n\n".join(f"[{index}] {text}" for index, text in enumerate(candidates, start=1))
        payload = self._json_chat(
            "Rank the candidates for answering the query. Return JSON with key scores containing one numeric relevance score per candidate in the same order, between 0 and 1.",
            f"Query: {query}\nLanguage: {language}\n\nCandidates:\n{candidate_block}",
        )
        scores = payload.get("scores", [])
        parsed = [clamp(float(score)) for score in scores[: len(candidates)]]
        while len(parsed) < len(candidates):
            parsed.append(0.0)
        return parsed

    def health_check(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "provider": self.name,
            "provider_type": self.config.provider_type,
            "base_url": self.config.base_url,
            "chat_model": self.config.chat_model,
            "embedding_model": self.config.embedding_model,
            "chat_ok": False,
            "embedding_ok": None if not self.config.embedding_model else False,
            "ok": False,
            "errors": [],
        }
        try:
            response = self._create_chat_completion(
                messages=[
                    {"role": "system", "content": "Reply with OK."},
                    {"role": "user", "content": "healthcheck"},
                ],
                max_output_tokens=1,
            )
            content = response.choices[0].message.content or ""
            result["chat_ok"] = bool(content.strip() or response.choices)
        except Exception as exc:
            result["errors"].append(f"chat: {exc}")

        if self.config.embedding_model:
            try:
                response = self.client.embeddings.create(model=self.config.embedding_model, input=["healthcheck"])
                result["embedding_ok"] = bool(response.data and response.data[0].embedding)
            except Exception as exc:
                result["errors"].append(f"embedding: {exc}")

        result["ok"] = bool(result["chat_ok"]) and (result["embedding_ok"] in {True, None})
        return result


class HeuristicProvider:
    def __init__(self, embed_dimension: int) -> None:
        self.name = "heuristic"
        self._embedder = LocalNgramEmbedder(embed_dimension)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed(texts)

    def answer_mcq(self, question: str, options: list[str], evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        evidence_tokens = set(tokenize(" ".join(evidence)))
        question_tokens = set(tokenize(question))
        best_option = options[0]
        best_score = -1.0
        for option in options:
            option_tokens = set(tokenize(option))
            score = len((option_tokens | question_tokens) & evidence_tokens) / max(1, len(option_tokens | question_tokens))
            if score > best_score:
                best_option = option
                best_score = score
        return ProviderResponse(text=best_option, provider_name=self.name, confidence=clamp(0.45 + best_score))

    def answer_mcq_batch(self, batch_items: list[dict[str, Any]], language: str, mode: str = "grounded") -> ProviderResponse:
        answers: list[dict[str, Any]] = []
        for item in batch_items:
            single = self.answer_mcq(item["question_text"], item["options"], item["evidence"], language, mode=mode)
            answers.append(
                {
                    "question_id": item["question_id"],
                    "answer_label": _option_label_for_text(single.text, item["options"]),
                    "answer_text": single.text,
                    "confidence": single.confidence,
                }
            )
        batch_confidence = sum(item["confidence"] for item in answers) / max(1, len(answers))
        return ProviderResponse(text="batch", provider_name=self.name, confidence=batch_confidence, metadata={"answers": answers})

    def answer_short(self, question: str, evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        sentence = _best_sentence(question, evidence)
        return ProviderResponse(text=sentence, provider_name=self.name, confidence=0.52 if sentence else 0.2)

    def answer_long(self, question: str, evidence: list[str], language: str, mode: str = "grounded") -> ProviderResponse:
        max_sentences = 2 if mode == "grounded" else 3 if mode == "semi_freeform" else 4
        sentences = dedupe_keep_order(_top_sentences(question, evidence, max_sentences=max_sentences))
        text = " ".join(sentences)
        return ProviderResponse(text=text, provider_name=self.name, confidence=0.5 if text else 0.2)

    def verify(self, question: str, answer: str, evidence: list[str], language: str) -> ProviderResponse:
        answer_tokens = set(tokenize(answer))
        evidence_tokens = set(tokenize(" ".join(evidence)))
        support = len(answer_tokens & evidence_tokens) / max(1, len(answer_tokens))
        verdict = "supported" if support >= 0.65 else "partially_supported" if support >= 0.35 else "unsupported"
        return ProviderResponse(
            text=verdict,
            provider_name=self.name,
            confidence=clamp(support),
            metadata={"contradiction": False},
        )

    def rerank(self, query: str, candidates: list[str], language: str) -> list[float]:
        query_tokens = set(tokenize(query))
        scores: list[float] = []
        for candidate in candidates:
            tokens = set(tokenize(candidate))
            overlap = len(tokens & query_tokens) / max(1, len(query_tokens))
            scores.append(clamp(overlap + min(0.15, len(tokens) / 120.0)))
        return scores

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "provider_type": "local",
            "base_url": None,
            "chat_model": None,
            "embedding_model": None,
            "chat_ok": True,
            "embedding_ok": True,
            "ok": True,
            "errors": [],
        }


def _best_sentence(question: str, evidence: list[str]) -> str:
    sentences = _top_sentences(question, evidence, max_sentences=1)
    return sentences[0] if sentences else ""


def _top_sentences(question: str, evidence: list[str], max_sentences: int) -> list[str]:
    question_tokens = set(tokenize(question))
    scored: list[tuple[float, str]] = []
    for chunk in evidence:
        for sentence in re.split(r"(?<=[\.\!\?])\s+", chunk):
            sentence = normalize_whitespace(sentence)
            if not sentence:
                continue
            tokens = set(tokenize(sentence))
            overlap = len(tokens & question_tokens) / max(1, len(question_tokens))
            scored.append((overlap + min(0.2, len(tokens) / 100.0), sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [sentence for _, sentence in scored[:max_sentences]]


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _normalize_mcq_answer(answer: str, options: list[str]) -> str:
    cleaned = normalize_whitespace(answer)
    if cleaned in options:
        return cleaned
    upper = cleaned.upper()
    if len(upper) == 1 and "A" <= upper <= chr(64 + len(options)):
        return options[ord(upper) - 65]
    for option in options:
        if option.lower() == cleaned.lower():
            return option
        if option.lower() in cleaned.lower():
            return option
    return cleaned


def _option_label_for_text(answer_text: str, options: list[str]) -> str:
    normalized = _normalize_mcq_answer(answer_text, options)
    if normalized in options:
        return chr(65 + options.index(normalized))
    return ""


class ProviderManager:
    def __init__(self, providers: list[BaseProvider], config: AppConfig) -> None:
        self.providers = providers
        self.config = config
        self.local_embedder = LocalNgramEmbedder(config.retrieval.embedding_dimension)

    def select_embedding_strategy(self) -> str:
        strategy = self.config.retrieval.embedding_strategy
        if strategy == "provider":
            if self.providers:
                return f"provider:{self.providers[0].name}"
            return f"local-ngram:{self.config.retrieval.embedding_dimension}"
        if strategy in {"local-hash", "local-ngram", "local"}:
            return f"local-ngram:{self.config.retrieval.embedding_dimension}"
        if strategy == "auto":
            if (self.config.retrieval.use_provider_embeddings or self.providers) and self.providers:
                return f"provider:{self.providers[0].name}"
            return f"local-ngram:{self.config.retrieval.embedding_dimension}"
        if strategy.startswith("provider:") or strategy.startswith("local-hash:") or strategy.startswith("local-ngram:"):
            return strategy
        return f"local-ngram:{self.config.retrieval.embedding_dimension}"

    def embed(self, texts: list[str], strategy: str | None = None) -> list[list[float]]:
        strategy = strategy or self.select_embedding_strategy()
        if strategy.startswith("local-hash:") or strategy.startswith("local-ngram:"):
            return self.local_embedder.embed(texts)
        if strategy.startswith("provider:"):
            provider_name = strategy.split(":", 1)[1]
            for provider in self.providers:
                if provider.name == provider_name:
                    return provider.embed(texts)
            raise RuntimeError(f"Embedding provider {provider_name} is not configured")
        raise RuntimeError(f"Unsupported embedding strategy: {strategy}")

    def get_dispatchable_provider_names(self) -> list[str]:
        dispatch_enabled = {provider.name: provider.dispatch_enabled for provider in self.config.providers}
        return [
            provider.name
            for provider in self.providers
            if provider.name != "heuristic" and dispatch_enabled.get(provider.name, True)
        ]

    def get_provider_concurrency_limits(self) -> dict[str, int]:
        limits: dict[str, int] = {}
        configured_limits = {provider.name: max(1, provider.max_concurrency) for provider in self.config.providers}
        dispatch_enabled = {provider.name: provider.dispatch_enabled for provider in self.config.providers}
        for provider in self.providers:
            if provider.name == "heuristic" or not dispatch_enabled.get(provider.name, True):
                continue
            limits[provider.name] = configured_limits.get(provider.name, 1)
        return limits

    def build_fallback_chain(self, preferred_provider: str | None = None) -> list[str]:
        ordered = self.get_dispatchable_provider_names()
        if preferred_provider and preferred_provider in ordered:
            ordered = [preferred_provider] + [name for name in ordered if name != preferred_provider]
        return ordered

    def _ordered_providers(self, preferred_names: list[str] | None = None) -> list[BaseProvider]:
        if not preferred_names:
            return list(self.providers)
        rank = {name: index for index, name in enumerate(preferred_names)}
        return sorted(self.providers, key=lambda provider: rank.get(provider.name, len(rank)))

    def _run_with_failover(self, method_name: str, *args: Any, preferred_names: list[str] | None = None) -> ProviderResponse:
        errors: list[str] = []
        for provider in self._ordered_providers(preferred_names):
            try:
                response = getattr(provider, method_name)(*args)
                if errors:
                    response.metadata.setdefault("provider_failures", list(errors))
                return response
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")
        if self.config.strict_provider_mode and self.providers:
            raise RuntimeError(f"All providers failed for {method_name}: {'; '.join(errors)}")
        heuristic = HeuristicProvider(self.config.retrieval.embedding_dimension)
        response = getattr(heuristic, method_name)(*args)
        response.metadata["provider_failures"] = errors
        return response

    def answer_mcq(
        self,
        question: str,
        options: list[str],
        evidence: list[str],
        language: str,
        mode: str = "grounded",
        preferred_names: list[str] | None = None,
    ) -> ProviderResponse:
        return self._run_with_failover("answer_mcq", question, options, evidence, language, mode, preferred_names=preferred_names)

    def answer_mcq_batch(
        self,
        batch_items: list[dict[str, Any]],
        language: str,
        mode: str = "grounded",
        preferred_names: list[str] | None = None,
    ) -> ProviderResponse:
        return self._run_with_failover("answer_mcq_batch", batch_items, language, mode, preferred_names=preferred_names)

    def answer_short(
        self,
        question: str,
        evidence: list[str],
        language: str,
        mode: str = "grounded",
        preferred_names: list[str] | None = None,
    ) -> ProviderResponse:
        return self._run_with_failover("answer_short", question, evidence, language, mode, preferred_names=preferred_names)

    def answer_long(
        self,
        question: str,
        evidence: list[str],
        language: str,
        mode: str = "grounded",
        preferred_names: list[str] | None = None,
    ) -> ProviderResponse:
        return self._run_with_failover("answer_long", question, evidence, language, mode, preferred_names=preferred_names)

    def verify(
        self,
        question: str,
        answer: str,
        evidence: list[str],
        language: str,
        preferred_names: list[str] | None = None,
    ) -> ProviderResponse:
        return self._run_with_failover("verify", question, answer, evidence, language, preferred_names=preferred_names)

    def rerank(self, query: str, candidates: list[str], language: str, preferred_names: list[str] | None = None) -> ProviderResponse:
        errors: list[str] = []
        for provider in self._ordered_providers(preferred_names):
            try:
                scores = provider.rerank(query, candidates, language)
                metadata = {"scores": scores}
                if errors:
                    metadata["provider_failures"] = list(errors)
                return ProviderResponse(text="reranked", provider_name=provider.name, confidence=0.8, metadata=metadata)
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")
        heuristic = HeuristicProvider(self.config.retrieval.embedding_dimension)
        scores = heuristic.rerank(query, candidates, language)
        return ProviderResponse(text="reranked", provider_name=heuristic.name, confidence=0.5, metadata={"scores": scores, "provider_failures": errors})

    def health_check(self) -> dict[str, Any]:
        providers = self.providers or ([HeuristicProvider(self.config.retrieval.embedding_dimension)] if self.config.enable_heuristic_provider else [])
        checks = [provider.health_check() for provider in providers]
        return {
            "ok": all(check["ok"] for check in checks) if checks else False,
            "provider_count": len(checks),
            "providers": checks,
        }


def build_provider_manager(config: AppConfig) -> ProviderManager:
    providers: list[BaseProvider] = []
    for provider_config in config.providers:
        errors: list[str] = []
        if provider_config.provider_type != "openai":
            errors.append(f"unsupported provider type: {provider_config.provider_type}")
        if not provider_config.api_key:
            errors.append("missing API key")
        if not provider_config.chat_model:
            errors.append("missing chat model")
        if errors:
            providers.append(
                InvalidConfiguredProvider(
                    name=provider_config.name,
                    provider_type=provider_config.provider_type,
                    base_url=provider_config.base_url,
                    chat_model=provider_config.chat_model,
                    embedding_model=provider_config.embedding_model,
                    errors=errors,
                )
            )
            continue
        providers.append(OpenAIChatProvider(provider_config))
    if not providers and config.enable_heuristic_provider:
        providers.append(HeuristicProvider(config.retrieval.embedding_dimension))
    return ProviderManager(providers, config)
