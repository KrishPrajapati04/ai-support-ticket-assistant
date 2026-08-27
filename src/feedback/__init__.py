"""Public feedback collection API."""

from src.feedback.store import build_feedback_payload, submit_feedback

__all__ = ["build_feedback_payload", "submit_feedback"]
