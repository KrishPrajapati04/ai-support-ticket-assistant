import requests
import pytest

from src.feedback.store import (
    build_feedback_payload,
    submit_feedback,
    validate_feedback_input,
)


@pytest.fixture
def assistant_result():
    return {
        "ticket_text": "My card was charged twice.",
        "category": {"category": "billing", "confidence": 0.91, "needs_review": False},
        "priority": {"priority": "high", "confidence": 0.88, "needs_review": True},
        "retrieval": {"search_mode": "category_filtered"},
        "sources": [{"article_id": "KB-007"}, {"article_id": "KB-009"}],
        "suggested_response": "Review both subscription transactions.",
        "assistant_needs_review": True,
        "internal_prompt": "must not be stored",
        "embedding_vector": [0.1, 0.2],
        "OPENROUTER_API_KEY": "must not be stored",
    }


@pytest.mark.parametrize("rating", ["accurate", "partially_accurate", "incorrect"])
def test_valid_feedback_ratings(rating):
    result = validate_feedback_input(rating)
    assert result["feedback_rating"] == rating


def test_invalid_rating_is_rejected():
    with pytest.raises(ValueError, match="rating"):
        validate_feedback_input("helpful")


def test_invalid_suggestions_are_rejected():
    with pytest.raises(ValueError, match="category"):
        validate_feedback_input("incorrect", user_suggested_category="security")
    with pytest.raises(ValueError, match="priority"):
        validate_feedback_input("incorrect", user_suggested_priority="urgent")


def test_comment_is_trimmed_and_oversized_comment_is_rejected():
    result = validate_feedback_input("accurate", user_comment="  Useful result.  ")
    assert result["user_comment"] == "Useful result."
    with pytest.raises(ValueError, match="1000"):
        validate_feedback_input("accurate", user_comment="x" * 1001)


def test_payload_preserves_only_allow_listed_result_fields(assistant_result):
    payload = build_feedback_payload(
        assistant_result,
        "result-123",
        "partially_accurate",
        "billing",
        "medium",
        "Priority should be lower.",
    )
    assert payload["ticket_text"] == assistant_result["ticket_text"]
    assert payload["predicted_category"] == "billing"
    assert payload["category_confidence"] == 0.91
    assert payload["category_needs_review"] is False
    assert payload["predicted_priority"] == "high"
    assert payload["priority_confidence"] == 0.88
    assert payload["priority_needs_review"] is True
    assert payload["assistant_needs_review"] is True
    assert payload["retrieval_search_mode"] == "category_filtered"
    assert payload["retrieved_source_ids"] == ["KB-007", "KB-009"]
    assert payload["suggested_response"] == "Review both subscription transactions."
    assert payload["review_status"] == "pending"
    assert "internal_prompt" not in payload
    assert "embedding_vector" not in payload
    assert "OPENROUTER_API_KEY" not in payload
    assert "must not be stored" not in repr(payload)


def test_storage_uses_supabase_rest_endpoint_and_timeout(
    assistant_result, monkeypatch
):
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.co/")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "private-test-key")
    payload = build_feedback_payload(assistant_result, "result-123", "accurate")
    call = {}

    class SuccessfulResponse:
        def raise_for_status(self):
            return None

    def fake_post(url, **kwargs):
        call["url"] = url
        call.update(kwargs)
        return SuccessfulResponse()

    result = submit_feedback(payload, request_post=fake_post)
    assert result["success"] is True
    assert call["url"] == "https://project.supabase.co/rest/v1/support_feedback"
    assert call["json"] == payload
    assert call["timeout"] == 10
    assert call["headers"]["Prefer"] == "return=minimal"


def test_storage_rejects_incomplete_payload(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "private-test-key")
    with pytest.raises(ValueError, match="valid feedback payload"):
        submit_feedback({"result_id": "result-123"}, request_post=lambda *args, **kwargs: None)


def test_missing_configuration_is_handled(assistant_result, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    payload = build_feedback_payload(assistant_result, "result-123", "accurate")
    result = submit_feedback(payload)
    assert result == {
        "success": False,
        "reason": "configuration",
        "message": "Feedback storage is currently unavailable.",
    }


def test_network_failure_is_sanitized(assistant_result, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "secret-test-key")
    payload = build_feedback_payload(assistant_result, "result-123", "incorrect")

    def failing_post(*args, **kwargs):
        raise requests.ConnectionError("request included secret-test-key")

    result = submit_feedback(payload, request_post=failing_post)
    assert result["success"] is False
    assert result["reason"] == "storage"
    assert "secret-test-key" not in repr(result)
