"""Pure formatting helpers for the Streamlit presentation layer."""


def format_confidence(value) -> str:
    """Format a model confidence score without describing it as probability."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "Not available"
    bounded_value = min(max(float(value), 0.0), 1.0)
    return f"{bounded_value:.1%}"


def build_view_model(result: dict) -> dict:
    """Extract display-safe fields from a structured assistant result."""
    result = result if isinstance(result, dict) else {}
    category = result.get("category") or {}
    priority = result.get("priority") or {}
    retrieval = result.get("retrieval") or {}
    generation = result.get("generation") or {}

    sources = []
    for source in result.get("sources") or []:
        if not isinstance(source, dict):
            continue
        sources.append({
            "article_id": str(source.get("article_id") or "Unknown"),
            "title": str(source.get("title") or "Untitled article"),
            "topic": str(source.get("topic") or "Not available"),
            "score": format_confidence(source.get("score")),
        })

    generation_error = str(generation.get("error") or "")
    generation_issue = (
        "configuration"
        if "OPENROUTER_API_KEY is not configured" in generation_error
        else "provider"
    )

    return {
        "category": str(category.get("category") or "Not available"),
        "category_confidence": format_confidence(category.get("confidence")),
        "category_needs_review": bool(category.get("needs_review", False)),
        "priority": str(priority.get("priority") or "Not available"),
        "priority_confidence": format_confidence(priority.get("confidence")),
        "priority_needs_review": bool(priority.get("needs_review", False)),
        "assistant_needs_review": bool(result.get("assistant_needs_review", False)),
        "search_mode": str(retrieval.get("search_mode") or "Not available"),
        "suggested_response": result.get("suggested_response"),
        "sources": sources,
        "generation_status": str(generation.get("status") or "unknown").lower(),
        "generation_issue": generation_issue,
        "provider": str(generation.get("provider") or "Not available"),
        "requested_model": str(generation.get("requested_model") or "Not available"),
        "actual_model": str(generation.get("actual_model") or "Not available"),
    }
