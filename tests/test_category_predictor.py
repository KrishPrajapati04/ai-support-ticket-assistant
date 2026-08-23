import pytest

from src.models.category_predictor import predict_category


def test_dashboard_ticket_prediction():
    result = predict_category(
        "The dashboard is blank and none of my charts are loading."
    )

    assert result["category"] == "dashboards"


def test_billing_ticket_prediction():
    result = predict_category(
        "I was charged twice for my subscription invoice."
    )

    assert result["category"] == "billing"


def test_prediction_returns_expected_structure():
    result = predict_category(
        "The dashboard is not loading any data."
    )

    assert "category" in result
    assert "confidence" in result
    assert "needs_review" in result


def test_confidence_is_valid_probability():
    result = predict_category(
        "The dashboard is not loading any data."
    )

    assert 0.0 <= result["confidence"] <= 1.0


def test_empty_ticket_raises_value_error():
    with pytest.raises(
        ValueError,
        match="ticket_text cannot be empty"
    ):
        predict_category("")


def test_whitespace_ticket_raises_value_error():
    with pytest.raises(
        ValueError,
        match="ticket_text cannot be empty"
    ):
        predict_category("     ")


def test_non_string_ticket_raises_type_error():
    with pytest.raises(
        TypeError,
        match="ticket_text must be a string"
    ):
        predict_category(12345)

def test_high_confidence_prediction_does_not_need_review():
    result = predict_category(
        "The dashboard is blank and none of my charts are loading."
    )

    assert result["needs_review"] is False


def test_low_confidence_prediction_needs_review():
    result = predict_category(
        "I cannot add a new member to our workspace."
    )

    assert result["needs_review"] is True


def test_invalid_confidence_threshold_raises_value_error():
    with pytest.raises(
        ValueError,
        match="confidence_threshold must be between 0 and 1",
    ):
        predict_category(
            "The dashboard is not loading.",
            confidence_threshold=1.5,
        )