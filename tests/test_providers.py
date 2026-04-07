from __future__ import annotations

from dataclasses import dataclass

from exam_rag.config import AppConfig, ProviderConfig
from exam_rag.providers import InvalidConfiguredProvider, LocalNgramEmbedder, OpenAIChatProvider, ProviderManager, ProviderResponse, build_provider_manager


@dataclass
class FailingProvider:
    name: str = "primary"

    def embed(self, texts):
        raise RuntimeError("boom")

    def answer_mcq(self, question, options, evidence, language, mode="grounded"):
        raise RuntimeError("boom")

    def answer_mcq_batch(self, batch_items, language, mode="grounded"):
        raise RuntimeError("boom")

    def answer_short(self, question, evidence, language, mode="grounded"):
        raise RuntimeError("boom")

    def answer_long(self, question, evidence, language, mode="grounded"):
        raise RuntimeError("boom")

    def verify(self, question, answer, evidence, language):
        raise RuntimeError("boom")

    def rerank(self, query, candidates, language):
        raise RuntimeError("boom")

    def health_check(self):
        return {
            "provider": self.name,
            "provider_type": "test",
            "base_url": None,
            "chat_model": None,
            "embedding_model": None,
            "chat_ok": False,
            "embedding_ok": False,
            "ok": False,
            "errors": ["boom"],
        }


@dataclass
class BackupProvider:
    name: str = "backup"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def answer_mcq(self, question, options, evidence, language, mode="grounded"):
        return ProviderResponse(text=options[1], provider_name=self.name, confidence=0.8)

    def answer_mcq_batch(self, batch_items, language, mode="grounded"):
        answers = []
        for item in batch_items:
            answers.append(
                {
                    "question_id": item["question_id"],
                    "answer_label": "B",
                    "answer_text": item["options"][1],
                    "confidence": 0.8,
                }
            )
        return ProviderResponse(text="batch", provider_name=self.name, confidence=0.8, metadata={"answers": answers})

    def answer_short(self, question, evidence, language, mode="grounded"):
        return ProviderResponse(text="backup answer", provider_name=self.name, confidence=0.8)

    def answer_long(self, question, evidence, language, mode="grounded"):
        return ProviderResponse(text="backup long answer", provider_name=self.name, confidence=0.8)

    def verify(self, question, answer, evidence, language):
        return ProviderResponse(text="supported", provider_name=self.name, confidence=0.9)

    def rerank(self, query, candidates, language):
        return [0.2 for _ in candidates]

    def health_check(self):
        return {
            "provider": self.name,
            "provider_type": "test",
            "base_url": None,
            "chat_model": "stub",
            "embedding_model": None,
            "chat_ok": True,
            "embedding_ok": None,
            "ok": True,
            "errors": [],
        }


def test_provider_manager_uses_backup_provider_after_failure():
    manager = ProviderManager([FailingProvider(), BackupProvider()], AppConfig())
    response = manager.answer_short("What is RAG?", ["RAG combines retrieval and generation."], "en")
    assert response.provider_name == "backup"
    assert response.text == "backup answer"


def test_provider_manager_rerank_uses_backup_provider_after_failure():
    manager = ProviderManager([FailingProvider(), BackupProvider()], AppConfig())
    response = manager.rerank("What is RAG?", ["RAG combines retrieval and generation."], "en")
    assert response.provider_name == "backup"
    assert response.metadata["scores"] == [0.2]


def test_provider_manager_health_check_reports_each_provider():
    manager = ProviderManager([FailingProvider(), BackupProvider()], AppConfig())
    summary = manager.health_check()
    assert summary["provider_count"] == 2
    assert summary["providers"][0]["ok"] is False
    assert summary["providers"][1]["ok"] is True


def test_provider_manager_mcq_batch_uses_backup_provider_after_failure():
    manager = ProviderManager([FailingProvider(), BackupProvider()], AppConfig())
    response = manager.answer_mcq_batch(
        [{"question_id": "1", "question_text": "Capital?", "options": ["Berlin", "Paris"], "evidence": ["Paris is capital."]}],
        "en",
    )
    assert response.provider_name == "backup"
    assert response.metadata["answers"][0]["answer_text"] == "Paris"


def test_build_provider_manager_keeps_invalid_provider_for_health_checks():
    config = AppConfig(
        providers=[
            ProviderConfig(name="broken-openai", provider_type="openai", api_key=None, chat_model="gpt-5-mini"),
        ]
    )
    manager = build_provider_manager(config)
    assert isinstance(manager.providers[0], InvalidConfiguredProvider)
    health = manager.health_check()
    assert health["providers"][0]["ok"] is False
    assert "missing API key" in health["providers"][0]["errors"]


def test_openai_provider_chat_completion_falls_back_across_token_parameters():
    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if "max_completion_tokens" in kwargs:
                raise RuntimeError("unsupported parameter")

            class Message:
                content = "OK"

            class Choice:
                message = Message()

            class Response:
                choices = [Choice()]

            return Response()

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeClient:
        def __init__(self):
            self.chat = FakeChat()

    provider = OpenAIChatProvider(
        ProviderConfig(name="openai", provider_type="openai", api_key="test", chat_model="gpt-5-mini")
    )
    provider.client = FakeClient()

    payload = provider.health_check()

    assert payload["chat_ok"] is True
    assert provider.client.chat.completions.calls[0].get("max_completion_tokens") == 1
    assert provider.client.chat.completions.calls[1].get("max_tokens") == 1


def test_openai_provider_embed_batches_large_requests():
    class FakeEmbeddings:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            inputs = kwargs["input"]

            class Item:
                def __init__(self, index):
                    self.embedding = [float(index), 1.0]

            class Response:
                data = [Item(index) for index, _ in enumerate(inputs)]

            return Response()

    class FakeClient:
        def __init__(self):
            self.embeddings = FakeEmbeddings()

    provider = OpenAIChatProvider(
        ProviderConfig(name="openai", provider_type="openai", api_key="test", chat_model="gpt-5.4-mini", embedding_model="text-embedding-3-large")
    )
    provider.client = FakeClient()

    texts = ["x" * 500_000, "y" * 500_000, "short"]
    vectors = provider.embed(texts)

    assert len(vectors) == 3
    assert len(provider.client.embeddings.calls) >= 2
    assert all(len(call["input"]) >= 1 for call in provider.client.embeddings.calls)


def test_local_ngram_embedder_is_deterministic_and_nonempty():
    embedder = LocalNgramEmbedder(128)

    first = embedder.embed(["Giấy phép lái xe", "Người điều khiển phương tiện"] )
    second = embedder.embed(["Giấy phép lái xe", "Người điều khiển phương tiện"] )

    assert first == second
    assert any(value != 0.0 for value in first[0])


def test_provider_manager_maps_local_hash_alias_to_local_ngram():
    config = AppConfig(retrieval=AppConfig().retrieval)
    config.retrieval.embedding_strategy = "local-hash"
    manager = ProviderManager([], config)

    strategy = manager.select_embedding_strategy()

    assert strategy.startswith("local-ngram:")
