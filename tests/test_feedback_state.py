from src.ui.feedback_state import ensure_feedback_state, start_feedback_for_new_result


def test_new_analysis_creates_result_id_and_resets_submission():
    state = {"feedback_submitted": True, "result_id": "old-id"}
    new_id = start_feedback_for_new_result(state)
    assert new_id != "old-id"
    assert state["result_id"] == new_id
    assert state["feedback_submitted"] is False


def test_result_id_stays_stable_for_same_displayed_result():
    state = {}
    first_id = ensure_feedback_state(state)
    second_id = ensure_feedback_state(state)
    assert second_id == first_id


def test_submitted_state_can_prevent_duplicate_session_submission():
    state = {"result_id": "stable-id", "feedback_submitted": True}
    assert ensure_feedback_state(state) == "stable-id"
    assert state["feedback_submitted"] is True
