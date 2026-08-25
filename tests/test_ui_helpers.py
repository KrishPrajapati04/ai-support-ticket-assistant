from src.ui.helpers import build_view_model, format_confidence


def test_format_confidence():
    assert format_confidence(0.794) == "79.4%"
    assert format_confidence(None) == "Not available"
    assert format_confidence(True) == "Not available"


def test_success_result_is_formatted_for_display():
    result = {
        "category": {"category": "billing", "confidence": 0.91, "needs_review": False},
        "priority": {"priority": "high", "confidence": 0.88, "needs_review": False},
        "retrieval": {"search_mode": "category_filtered"},
        "suggested_response": "Review the duplicate transactions.",
        "sources": [{
            "article_id": "KB-007", "title": "Resolving Duplicate Charges",
            "topic": "billing", "score": 0.642,
        }],
        "assistant_needs_review": False,
        "generation": {
            "status": "success", "provider": "openrouter",
            "requested_model": "demo/model", "actual_model": "demo/model-v2",
        },
    }
    view = build_view_model(result)
    assert view["category_confidence"] == "91.0%"
    assert view["priority_confidence"] == "88.0%"
    assert view["sources"][0]["score"] == "64.2%"
    assert view["generation_status"] == "success"
    assert view["suggested_response"] == "Review the duplicate transactions."


def test_generation_failure_preserves_other_display_data():
    result = {
        "category": {"category": "billing", "confidence": 0.7},
        "priority": {"priority": "medium", "confidence": 0.65},
        "retrieval": {"search_mode": "global_fallback"},
        "sources": [{"article_id": "KB-007", "title": "Billing help"}],
        "assistant_needs_review": True,
        "suggested_response": None,
        "generation": {
            "status": "failure", "provider": "openrouter",
            "error": "Sensitive provider detail that must not be displayed",
        },
    }
    view = build_view_model(result)
    assert view["generation_status"] == "failure"
    assert view["generation_issue"] == "provider"
    assert view["assistant_needs_review"] is True
    assert view["sources"][0]["article_id"] == "KB-007"
    assert "error" not in view


def test_missing_metadata_is_handled_without_exposing_secrets():
    result = {
        "generation": {"status": "failure", "OPENROUTER_API_KEY": "secret-value"},
        "sources": [None, {}],
    }
    view = build_view_model(result)
    assert view["category"] == "Not available"
    assert view["requested_model"] == "Not available"
    assert view["sources"][0]["article_id"] == "Unknown"
    assert "secret-value" not in repr(view)


def test_missing_openrouter_configuration_gets_safe_ui_signal():
    result = {
        "generation": {
            "status": "failure",
            "error": "OPENROUTER_API_KEY is not configured.",
        }
    }

    view = build_view_model(result)

    assert view["generation_issue"] == "configuration"
    assert "error" not in view
