"""Streamlit interface for the support ticket assistant."""

import streamlit as st

from src.rag.assistant import generate_support_assistance
from src.ui.helpers import build_view_model


EXAMPLE_TICKETS = {
    "Choose an example...": "",
    "Billing — duplicate charge": "My card was charged twice for the same subscription period.",
    "Dashboard — blank charts": "My dashboard loads, but all charts are blank even after refreshing.",
    "Connector — Salesforce sync": "Our Salesforce connector stopped syncing new records this morning.",
    "Alerts — notifications missing": "The alert rule is enabled, but no notification is being sent.",
    "Workspace — editing access": "A teammate can view the workspace but cannot edit the dashboard.",
}


def _load_example() -> None:
    selected = st.session_state.example_ticket
    if selected != "Choose an example...":
        st.session_state.ticket_text = EXAMPLE_TICKETS[selected]


def _render_triage(view: dict) -> None:
    st.subheader("Triage Summary")
    category_column, priority_column = st.columns(2)
    category_column.metric("Predicted category", view["category"].replace("_", " ").title())
    category_column.caption(f"Model confidence: {view['category_confidence']}")
    priority_column.metric("Predicted priority", view["priority"].title())
    priority_column.caption(f"Model confidence: {view['priority_confidence']}")

    if view["assistant_needs_review"]:
        st.warning("Human review recommended")
    else:
        st.success("Automated suggestion available — agent review is still advised")

    review_reasons = []
    if view["category_needs_review"]:
        review_reasons.append("category prediction")
    if view["priority_needs_review"]:
        review_reasons.append("priority prediction")
    if review_reasons:
        st.caption("Review flag: " + " and ".join(review_reasons))


def _render_response(view: dict) -> None:
    st.subheader("Suggested Support Response")
    st.caption("AI-generated draft for a support agent to review and edit.")
    if view["generation_status"] == "success" and view["suggested_response"]:
        st.info(view["suggested_response"])
    else:
        st.error("AI response generation is temporarily unavailable.")
        if view["generation_issue"] == "configuration":
            st.warning(
                "OpenRouter is not configured. Add the required values to the "
                "project-root .env file to enable response generation."
            )
        st.caption("Triage and knowledge retrieval completed; review the sources below.")


def _render_sources(view: dict) -> None:
    st.subheader("Knowledge Sources")
    if not view["sources"]:
        st.info("No knowledge-base sources were returned.")
        return
    for rank, source in enumerate(view["sources"], start=1):
        with st.container(border=True):
            st.markdown(f"**{rank}. {source['title']}**")
            left, middle, right = st.columns(3)
            left.caption(f"Article ID: {source['article_id']}")
            middle.caption(f"Topic: {source['topic'].replace('_', ' ').title()}")
            right.caption(f"Similarity score: {source['score']}")


def _render_system_details(view: dict) -> None:
    with st.expander("System details and transparency"):
        st.caption("Similarity scores describe retrieval ranking, not correctness.")
        st.write("Retrieval search mode:", view["search_mode"])
        st.write("LLM provider:", view["provider"])
        st.write("Requested model:", view["requested_model"])
        st.write("Actual model:", view["actual_model"])
        st.write("Generation status:", view["generation_status"].title())


def main() -> None:
    st.set_page_config(page_title="Support Ticket Assistant", page_icon="🎫", layout="wide")
    st.title("AI Support Ticket Triage & Knowledge Assistant")
    st.caption(
        "Classify, prioritize, retrieve relevant guidance, and draft a grounded "
        "support response for agent review."
    )
    st.selectbox(
        "Try an example ticket", EXAMPLE_TICKETS, key="example_ticket", on_change=_load_example
    )
    ticket_text = st.text_area(
        "Support ticket",
        key="ticket_text",
        height=180,
        placeholder="Describe the customer's issue, impact, and urgency...",
    )
    analyze = st.button(
        "Analyze Ticket", type="primary", disabled=not ticket_text.strip(), use_container_width=True
    )

    if analyze:
        try:
            with st.spinner("Analyzing ticket and retrieving guidance..."):
                st.session_state.assistant_result = generate_support_assistance(ticket_text, top_k=3)
        except (TypeError, ValueError):
            st.error("Enter a valid support ticket before running analysis.")
        except Exception:
            st.error(
                "The assistant could not complete this analysis. "
                "Please try again or ask an agent to review the ticket."
            )

    result = st.session_state.get("assistant_result")
    if result:
        st.divider()
        view = build_view_model(result)
        _render_triage(view)
        _render_response(view)
        _render_sources(view)
        _render_system_details(view)


if __name__ == "__main__":
    main()
