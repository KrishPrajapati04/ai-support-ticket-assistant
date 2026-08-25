import json

import pytest

from src.rag import assistant
from src.rag.llm_client import LLMProviderError


class FakeLLM:
    provider = "fake"
    requested_model = "fake-model"

    def __init__(self):
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages

        return {
            "text": "Deterministic grounded response.",
            "provider": self.provider,
            "requested_model": self.requested_model,
            "actual_model": self.requested_model,
        }


class FailingLLM:
    provider = "fake"
    requested_model = "failing-model"

    def generate(self, messages):
        raise LLMProviderError(
            "Simulated provider failure."
        )


@pytest.fixture
def fake_pipeline(monkeypatch):
    category = {
        "category": "billing",
        "confidence": 0.91,
        "needs_review": False,
    }
    priority = {
        "priority": "high",
        "confidence": 0.88,
        "needs_review": False,
    }
    retrieval = {
        "predicted_category": "billing",
        "category_confidence": 0.91,
        "category_needs_review": False,
        "search_mode": "category_filtered",
        "results": [
            {
                "article_id": "KB-007",
                "title": "Resolving Duplicate Subscription Charges",
                "topic": "billing",
                "summary": "Resolve duplicate charges.",
                "content": "Review both transactions and invoice details.",
                "score": 0.64,
            },
            {
                "article_id": "KB-009",
                "title": "Managing Subscription Plans",
                "topic": "billing",
                "summary": "Manage subscriptions.",
                "content": "Check for multiple billed subscriptions.",
                "score": 0.35,
            },
        ],
    }
    calls = {}

    monkeypatch.setattr(
        assistant,
        "predict_category",
        lambda ticket_text: category,
    )
    monkeypatch.setattr(
        assistant,
        "predict_priority",
        lambda ticket_text: priority,
    )

    def fake_retrieve(
        ticket_text,
        top_k,
        category_result,
    ):
        calls["ticket_text"] = ticket_text
        calls["top_k"] = top_k
        calls["category_result"] = category_result
        return retrieval

    monkeypatch.setattr(
        assistant,
        "retrieve_articles_category_aware_faiss",
        fake_retrieve,
    )

    return {
        "category": category,
        "priority": priority,
        "retrieval": retrieval,
        "calls": calls,
    }


def test_successful_assistance_propagates_pipeline_results(
    fake_pipeline,
    monkeypatch,
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    fake_llm = FakeLLM()

    result = assistant.generate_support_assistance(
        "I was charged twice.",
        top_k=2,
        llm_client=fake_llm,
    )

    assert result["category"] == fake_pipeline["category"]
    assert result["priority"] == fake_pipeline["priority"]
    assert result["retrieval"]["search_mode"] == (
        "category_filtered"
    )
    assert result["retrieval"]["result_count"] == 2
    assert fake_pipeline["calls"]["top_k"] == 2
    assert fake_pipeline["calls"]["category_result"] is (
        fake_pipeline["category"]
    )
    assert fake_llm.received_messages
    assert "KB-007" in fake_llm.received_messages[1]["content"]
    assert result["suggested_response"] == (
        "Deterministic grounded response."
    )
    assert result["sources"] == [
        {
            "article_id": "KB-007",
            "title": "Resolving Duplicate Subscription Charges",
            "topic": "billing",
            "score": 0.64,
        },
        {
            "article_id": "KB-009",
            "title": "Managing Subscription Plans",
            "topic": "billing",
            "score": 0.35,
        },
    ]
    assert result["assistant_needs_review"] is False
    assert result["generation"]["status"] == "success"


@pytest.mark.parametrize(
    "review_field",
    ["category", "priority"],
)
def test_classifier_review_marks_assistant_for_review(
    fake_pipeline,
    review_field,
):
    fake_pipeline[review_field]["needs_review"] = True

    result = assistant.generate_support_assistance(
        "I was charged twice.",
        llm_client=FakeLLM(),
    )

    assert result["assistant_needs_review"] is True


def test_provider_failure_preserves_triage_retrieval_and_sources(
    fake_pipeline,
):
    result = assistant.generate_support_assistance(
        "I was charged twice.",
        llm_client=FailingLLM(),
    )

    assert result["category"] == fake_pipeline["category"]
    assert result["priority"] == fake_pipeline["priority"]
    assert result["retrieval"]["search_mode"] == (
        "category_filtered"
    )
    assert result["sources"][0]["article_id"] == "KB-007"
    assert result["suggested_response"] is None
    assert result["assistant_needs_review"] is True
    assert result["generation"]["status"] == "failure"
    assert result["generation"]["error"] == (
        "Simulated provider failure."
    )


def test_missing_default_client_key_returns_structured_failure(
    fake_pipeline,
    monkeypatch,
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")

    result = assistant.generate_support_assistance(
        "I was charged twice."
    )

    serialized_result = json.dumps(result)

    assert result["generation"]["status"] == "failure"
    assert result["generation"]["requested_model"] == (
        "openrouter/free"
    )
    assert result["suggested_response"] is None
    assert result["assistant_needs_review"] is True
    assert "Authorization" not in serialized_result


@pytest.mark.parametrize(
    ("ticket_text", "error", "message"),
    [
        ("", ValueError, "ticket_text cannot be empty"),
        ("   ", ValueError, "ticket_text cannot be empty"),
        (123, TypeError, "ticket_text must be a string"),
    ],
)
def test_invalid_ticket_is_rejected(
    ticket_text,
    error,
    message,
):
    with pytest.raises(
        error,
        match=message,
    ):
        assistant.generate_support_assistance(
            ticket_text,
            llm_client=FakeLLM(),
        )


@pytest.mark.parametrize(
    ("top_k", "error", "message"),
    [
        (0, ValueError, "top_k must be at least 1"),
        (-1, ValueError, "top_k must be at least 1"),
        (True, TypeError, "top_k must be an integer"),
        (1.5, TypeError, "top_k must be an integer"),
        ("3", TypeError, "top_k must be an integer"),
    ],
)
def test_invalid_top_k_is_rejected(
    top_k,
    error,
    message,
):
    with pytest.raises(
        error,
        match=message,
    ):
        assistant.generate_support_assistance(
            "Valid ticket",
            top_k=top_k,
            llm_client=FakeLLM(),
        )
