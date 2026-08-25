import numpy as np
import pytest

from src.retrieval import semantic_retriever


@pytest.fixture
def fake_retrieval_data(monkeypatch):
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.2, 0.98],
        ],
        dtype=np.float32,
    )

    article_ids = [
        "KB-001",
        "KB-007",
        "KB-008",
    ]

    article_lookup = {
        "KB-001": {
            "article_id": "KB-001",
            "title": "Creating Alerts",
            "topic": "alerts",
            "summary": "Create an alert.",
        },
        "KB-007": {
            "article_id": "KB-007",
            "title": "Resolving Duplicate Charges",
            "topic": "billing",
            "summary": "Resolve a duplicate charge.",
        },
        "KB-008": {
            "article_id": "KB-008",
            "title": "Downloading Invoices",
            "topic": "billing",
            "summary": "Download an invoice.",
        },
    }

    monkeypatch.setattr(
        semantic_retriever,
        "_load_retrieval_data",
        lambda: (
            embeddings,
            article_ids,
            article_lookup,
        ),
    )

    monkeypatch.setattr(
        semantic_retriever,
        "_encode_query",
        lambda query, expected_dimension: np.array(
            [0.0, 1.0],
            dtype=np.float32,
        ),
    )


def test_global_retrieval_ranks_expected_article_first(
    fake_retrieval_data,
):
    results = semantic_retriever.retrieve_articles(
        "I was charged twice.",
        top_k=3,
    )

    assert results[0]["article_id"] == "KB-007"


def test_confident_category_uses_category_filter(
    fake_retrieval_data,
    monkeypatch,
):
    monkeypatch.setattr(
        semantic_retriever,
        "predict_category",
        lambda query: {
            "category": "billing",
            "confidence": 0.90,
            "needs_review": False,
        },
    )

    result = (
        semantic_retriever
        .retrieve_articles_category_aware(
            "I was charged twice.",
        )
    )

    assert result["search_mode"] == "category_filtered"


def test_low_confidence_category_uses_global_fallback(
    fake_retrieval_data,
    monkeypatch,
):
    monkeypatch.setattr(
        semantic_retriever,
        "predict_category",
        lambda query: {
            "category": "billing",
            "confidence": 0.40,
            "needs_review": True,
        },
    )

    result = (
        semantic_retriever
        .retrieve_articles_category_aware(
            "Uncertain ticket.",
        )
    )

    assert result["search_mode"] == "global_fallback"
    assert len(result["results"]) == 3


def test_category_filter_excludes_other_topics(
    fake_retrieval_data,
    monkeypatch,
):
    monkeypatch.setattr(
        semantic_retriever,
        "predict_category",
        lambda query: {
            "category": "billing",
            "confidence": 0.90,
            "needs_review": False,
        },
    )

    result = (
        semantic_retriever
        .retrieve_articles_category_aware(
            "I was charged twice.",
            top_k=10,
        )
    )

    assert all(
        article["topic"] == "billing"
        for article in result["results"]
    )
    assert "KB-001" not in {
        article["article_id"]
        for article in result["results"]
    }


def test_hybrid_result_contains_required_metadata(
    fake_retrieval_data,
    monkeypatch,
):
    monkeypatch.setattr(
        semantic_retriever,
        "predict_category",
        lambda query: {
            "category": "billing",
            "confidence": 0.90,
            "needs_review": False,
        },
    )

    result = (
        semantic_retriever
        .retrieve_articles_category_aware(
            "I was charged twice.",
        )
    )

    assert {
        "predicted_category",
        "category_confidence",
        "category_needs_review",
        "search_mode",
        "results",
    } <= result.keys()

    assert {
        "article_id",
        "title",
        "topic",
        "summary",
        "score",
    } <= result["results"][0].keys()


def test_empty_query_is_rejected(fake_retrieval_data):
    with pytest.raises(
        ValueError,
        match="query cannot be empty",
    ):
        semantic_retriever.retrieve_articles("")


def test_whitespace_query_is_rejected(fake_retrieval_data):
    with pytest.raises(
        ValueError,
        match="query cannot be empty",
    ):
        semantic_retriever.retrieve_articles("   ")


def test_non_string_query_is_rejected(fake_retrieval_data):
    with pytest.raises(
        TypeError,
        match="query must be a string",
    ):
        semantic_retriever.retrieve_articles(123)


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_is_rejected(
    fake_retrieval_data,
    top_k,
):
    with pytest.raises(
        ValueError,
        match="top_k must be at least 1",
    ):
        semantic_retriever.retrieve_articles(
            "Valid query",
            top_k=top_k,
        )


@pytest.mark.parametrize("top_k", [1.5, "3", True])
def test_invalid_top_k_type_is_rejected(
    fake_retrieval_data,
    top_k,
):
    with pytest.raises(
        TypeError,
        match="top_k must be an integer",
    ):
        semantic_retriever.retrieve_articles(
            "Valid query",
            top_k=top_k,
        )
