import pytest

from src.models.priority_predictor import predict_priority


def test_critical_ticket_prediction():
    result = predict_priority(
        "All production dashboards are completely down "
        "and no users can access any metrics."
    )

    assert result["priority"] == "critical"


def test_low_priority_ticket_prediction():
    result = predict_priority(
        "How do I connect our Slack workspace?"
    )

    assert result["priority"] == "low"


def test_prediction_returns_expected_structure():
    result = predict_priority(
        "How do I schedule a weekly report?"
    )

    assert "priority" in result
    assert "confidence" in result
    assert "needs_review" in result


def test_confidence_is_valid_probability():
    result = predict_priority(
        "All production dashboards are down."
    )

    assert 0.0 <= result["confidence"] <= 1.0


def test_high_confidence_prediction_does_not_need_review():
    result = predict_priority(
        "All production dashboards are completely down "
        "and no users can access any metrics."
    )

    assert result["needs_review"] is False


def test_low_confidence_prediction_needs_review():
    result = predict_priority(
        "We were charged twice and our account access is "
        "blocked because of the billing issue."
    )

    assert result["needs_review"] is True


def test_empty_ticket_raises_value_error():
    with pytest.raises(
        ValueError,
        match="ticket_text cannot be empty",
    ):
        predict_priority("")


def test_whitespace_ticket_raises_value_error():
    with pytest.raises(
        ValueError,
        match="ticket_text cannot be empty",
    ):
        predict_priority("     ")


def test_non_string_ticket_raises_type_error():
    with pytest.raises(
        TypeError,
        match="ticket_text must be a string",
    ):
        predict_priority(12345)


def test_invalid_confidence_threshold_raises_value_error():
    with pytest.raises(
        ValueError,
        match="confidence_threshold must be between 0 and 1",
    ):
        predict_priority(
            "Production is down.",
            confidence_threshold=1.5,
        )