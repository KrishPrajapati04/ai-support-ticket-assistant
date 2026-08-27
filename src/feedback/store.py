"""Validate feedback and store it through the Supabase REST API."""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPABASE_TIMEOUT_SECONDS = 10
VALID_RATINGS = {"accurate", "partially_accurate", "incorrect"}
VALID_CATEGORIES = {
    "alerts",
    "attribution",
    "billing",
    "connectors",
    "dashboards",
    "northstar",
    "reports",
    "users_workspace",
}
VALID_PRIORITIES = {"low", "medium", "high", "critical"}
MAX_COMMENT_LENGTH = 1000


def _optional_choice(value, allowed: set[str], field_name: str) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Invalid {field_name}.")
    return value


def validate_feedback_input(
    feedback_rating: str,
    user_suggested_category: str | None = None,
    user_suggested_priority: str | None = None,
    user_comment: str | None = None,
) -> dict:
    """Validate and normalize fields supplied by the feedback author."""
    if feedback_rating not in VALID_RATINGS:
        raise ValueError("Invalid feedback rating.")

    category = _optional_choice(
        user_suggested_category, VALID_CATEGORIES, "suggested category"
    )
    priority = _optional_choice(
        user_suggested_priority, VALID_PRIORITIES, "suggested priority"
    )
    if user_comment is not None and not isinstance(user_comment, str):
        raise ValueError("Comment must be text.")
    comment = (user_comment or "").strip() or None
    if comment and len(comment) > MAX_COMMENT_LENGTH:
        raise ValueError(f"Comment must be {MAX_COMMENT_LENGTH} characters or fewer.")

    return {
        "feedback_rating": feedback_rating,
        "user_suggested_category": category,
        "user_suggested_priority": priority,
        "user_comment": comment,
    }


def build_feedback_payload(
    result: dict,
    result_id: str,
    feedback_rating: str,
    user_suggested_category: str | None = None,
    user_suggested_priority: str | None = None,
    user_comment: str | None = None,
) -> dict:
    """Build the allow-listed database payload from one displayed result."""
    if not isinstance(result, dict):
        raise ValueError("Assistant result is required.")
    if not isinstance(result_id, str) or not result_id.strip():
        raise ValueError("Result ID is required.")

    category = result.get("category") or {}
    priority = result.get("priority") or {}
    retrieval = result.get("retrieval") or {}
    user_fields = validate_feedback_input(
        feedback_rating,
        user_suggested_category,
        user_suggested_priority,
        user_comment,
    )
    source_ids = [
        source["article_id"]
        for source in result.get("sources") or []
        if isinstance(source, dict) and source.get("article_id")
    ]

    return {
        "result_id": result_id.strip(),
        "ticket_text": result.get("ticket_text"),
        "predicted_category": category.get("category"),
        "category_confidence": category.get("confidence"),
        "category_needs_review": bool(category.get("needs_review", False)),
        "predicted_priority": priority.get("priority"),
        "priority_confidence": priority.get("confidence"),
        "priority_needs_review": bool(priority.get("needs_review", False)),
        "assistant_needs_review": bool(result.get("assistant_needs_review", False)),
        "retrieval_search_mode": retrieval.get("search_mode"),
        "retrieved_source_ids": source_ids,
        "suggested_response": result.get("suggested_response"),
        **user_fields,
        "review_status": "pending",
    }


def submit_feedback(payload: dict, request_post=None) -> dict:
    """Insert one validated feedback record without exposing provider details."""
    required_fields = (
        "result_id",
        "ticket_text",
        "predicted_category",
        "category_confidence",
        "predicted_priority",
        "priority_confidence",
        "feedback_rating",
        "review_status",
    )
    if not isinstance(payload, dict) or any(
        field not in payload or payload[field] is None or payload[field] == ""
        for field in required_fields
    ):
        raise ValueError("A valid feedback payload is required.")
    validate_feedback_input(
        payload["feedback_rating"],
        payload.get("user_suggested_category"),
        payload.get("user_suggested_priority"),
        payload.get("user_comment"),
    )
    if payload["review_status"] != "pending":
        raise ValueError("Submitted feedback must be pending review.")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    supabase_url = os.getenv("SUPABASE_URL")
    anon_key = os.getenv("SUPABASE_ANON_KEY")
    if not supabase_url or not anon_key:
        return {
            "success": False,
            "reason": "configuration",
            "message": "Feedback storage is currently unavailable.",
        }

    post = request_post or requests.post
    endpoint = f"{supabase_url.rstrip('/')}/rest/v1/support_feedback"
    headers = {
        "apikey": anon_key,
        "Authorization": f"Bearer {anon_key}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }
    try:
        response = post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=SUPABASE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException:
        return {
            "success": False,
            "reason": "storage",
            "message": "Feedback could not be saved right now. Please try again later.",
        }

    return {"success": True, "message": "Feedback recorded."}
