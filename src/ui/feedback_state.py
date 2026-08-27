"""Small session-state helpers for feedback attached to an analysis result."""

from uuid import uuid4


def start_feedback_for_new_result(session_state: dict) -> str:
    """Reset feedback state and assign one ID to a newly displayed result."""
    result_id = str(uuid4())
    session_state["result_id"] = result_id
    session_state["feedback_submitted"] = False
    return result_id


def ensure_feedback_state(session_state: dict) -> str:
    """Keep the existing result ID stable across ordinary Streamlit reruns."""
    if not session_state.get("result_id"):
        return start_feedback_for_new_result(session_state)
    session_state.setdefault("feedback_submitted", False)
    return session_state["result_id"]
