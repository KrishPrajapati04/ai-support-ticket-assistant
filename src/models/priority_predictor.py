from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TFIDF_PATH = (
    PROJECT_ROOT
    / "models"
    / "priority_tfidf.joblib"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "priority_classifier.joblib"
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.60


priority_tfidf = joblib.load(TFIDF_PATH)
priority_model = joblib.load(MODEL_PATH)


def predict_priority(
    ticket_text: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    """
    Predict the priority of a support ticket.

    Args:
        ticket_text:
            Combined support-ticket text.

        confidence_threshold:
            Minimum confidence required before the prediction
            is considered suitable for automatic triage.

    Returns:
        Dictionary containing predicted priority,
        confidence score, and whether human review
        is recommended.
    """

    if not isinstance(ticket_text, str):
        raise TypeError(
            "ticket_text must be a string."
        )

    if not isinstance(confidence_threshold, (int, float)):
        raise TypeError(
            "confidence_threshold must be a number."
        )

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            "confidence_threshold must be between 0 and 1."
        )

    ticket_text = ticket_text.strip()

    if not ticket_text:
        raise ValueError(
            "ticket_text cannot be empty."
        )

    ticket_vector = priority_tfidf.transform(
        [ticket_text]
    )

    probabilities = priority_model.predict_proba(
        ticket_vector
    )[0]

    predicted_index = probabilities.argmax()

    predicted_priority = (
        priority_model.classes_[
            predicted_index
        ]
    )

    confidence = float(
        probabilities[predicted_index]
    )

    needs_review = (
        confidence < confidence_threshold
    )

    return {
        "priority": str(predicted_priority),
        "confidence": confidence,
        "needs_review": needs_review,
    }