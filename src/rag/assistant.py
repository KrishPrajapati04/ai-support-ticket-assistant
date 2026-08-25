from src.models.category_predictor import predict_category
from src.models.priority_predictor import predict_priority
from src.rag.llm_client import (
    LLMClientError,
    OpenRouterClient,
    get_configured_model,
)
from src.rag.prompt_builder import build_grounded_prompt
from src.retrieval.semantic_retriever import (
    retrieve_articles_category_aware_faiss,
)


def _validate_inputs(
    ticket_text: str,
    top_k: int,
) -> str:
    if not isinstance(ticket_text, str):
        raise TypeError(
            "ticket_text must be a string"
        )

    ticket_text = ticket_text.strip()

    if not ticket_text:
        raise ValueError(
            "ticket_text cannot be empty"
        )

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError(
            "top_k must be an integer"
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1"
        )

    return ticket_text


def _build_sources(
    retrieved_articles: list[dict],
) -> list[dict]:
    """Create canonical source metadata from retrieval results."""

    return [
        {
            "article_id": article["article_id"],
            "title": article["title"],
            "topic": article["topic"],
            "score": article["score"],
        }
        for article in retrieved_articles
    ]


def generate_support_assistance(
    ticket_text: str,
    top_k: int = 3,
    llm_client=None,
) -> dict:
    """Run triage, FAISS retrieval, and grounded response generation."""

    ticket_text = _validate_inputs(
        ticket_text,
        top_k,
    )

    category = predict_category(
        ticket_text
    )
    priority = predict_priority(
        ticket_text
    )

    retrieval = (
        retrieve_articles_category_aware_faiss(
            ticket_text,
            top_k=top_k,
            category_result=category,
        )
    )
    retrieved_articles = retrieval["results"]
    sources = _build_sources(
        retrieved_articles
    )

    messages = build_grounded_prompt(
        ticket_text,
        category,
        priority,
        retrieved_articles,
    )

    assistant_needs_review = bool(
        category["needs_review"]
        or priority["needs_review"]
    )

    active_client = llm_client

    try:
        if active_client is None:
            active_client = OpenRouterClient()

        generation_result = active_client.generate(
            messages
        )

        suggested_response = generation_result["text"]
        generation = {
            "status": "success",
            "provider": generation_result.get(
                "provider",
                getattr(active_client, "provider", "unknown"),
            ),
            "requested_model": generation_result.get(
                "requested_model",
                getattr(active_client, "requested_model", None),
            ),
            "actual_model": generation_result.get(
                "actual_model"
            ),
        }
    except LLMClientError as error:
        suggested_response = None
        assistant_needs_review = True

        if active_client is None:
            provider = "openrouter"
            requested_model = get_configured_model()
        else:
            provider = getattr(
                active_client,
                "provider",
                "unknown",
            )
            requested_model = getattr(
                active_client,
                "requested_model",
                None,
            )

        generation = {
            "status": "failure",
            "provider": provider,
            "requested_model": requested_model,
            "actual_model": None,
            "error": str(error),
        }

    return {
        "ticket_text": ticket_text,
        "category": category,
        "priority": priority,
        "retrieval": {
            "predicted_category": retrieval[
                "predicted_category"
            ],
            "category_confidence": retrieval[
                "category_confidence"
            ],
            "category_needs_review": retrieval[
                "category_needs_review"
            ],
            "search_mode": retrieval["search_mode"],
            "result_count": len(retrieved_articles),
        },
        "suggested_response": suggested_response,
        "sources": sources,
        "assistant_needs_review": assistant_needs_review,
        "generation": generation,
    }
