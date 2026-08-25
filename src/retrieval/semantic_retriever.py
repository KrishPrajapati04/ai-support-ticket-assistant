import json
from functools import lru_cache

import numpy as np

from src.models.category_predictor import predict_category
from src.retrieval.article_text import DEFAULT_KB_PATH
from src.retrieval.embedding_store import load_embedding_store


MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)


def _validate_inputs(
    query: str,
    top_k: int,
) -> str:
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    query = query.strip()

    if not query:
        raise ValueError("query cannot be empty")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    return query


@lru_cache(maxsize=1)
def _load_retrieval_data():
    """Load and verify persisted embeddings and KB article metadata."""

    embeddings, article_ids = load_embedding_store()

    with open(
        DEFAULT_KB_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        articles = json.load(file)

    article_lookup = {}

    for article in articles:
        article_id = article["article_id"]

        if article_id in article_lookup:
            raise ValueError(
                f"Duplicate article ID in knowledge base: {article_id}"
            )

        article_lookup[article_id] = article

    missing_article_ids = [
        article_id
        for article_id in article_ids
        if article_id not in article_lookup
    ]

    if missing_article_ids:
        raise ValueError(
            "Persisted article IDs are missing from the knowledge base: "
            f"{missing_article_ids}"
        )

    return embeddings, article_ids, article_lookup


@lru_cache(maxsize=1)
def _load_embedding_model():
    """Load the query embedding model once, on first use."""

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL_NAME
    )


def _encode_query(
    query: str,
    expected_dimension: int,
) -> np.ndarray:
    model = _load_embedding_model()

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(
        query_embedding
    )

    if query_embedding.ndim != 1:
        raise ValueError("query embedding must be a 1D array")

    if query_embedding.shape[0] != expected_dimension:
        raise ValueError(
            "query embedding dimension does not match KB embeddings"
        )

    if not np.isfinite(query_embedding).all():
        raise ValueError(
            "query embedding must contain only finite values"
        )

    return query_embedding


def _rank_articles(
    query: str,
    top_k: int,
    candidate_indices: list[int],
    embeddings: np.ndarray,
    article_ids: list[str],
    article_lookup: dict[str, dict],
) -> list[dict]:
    query_embedding = _encode_query(
        query,
        expected_dimension=embeddings.shape[1],
    )

    scored_indices = [
        (
            index,
            float(
                embeddings[index]
                @ query_embedding
            ),
        )
        for index in candidate_indices
    ]

    scored_indices.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    results = []

    for index, score in scored_indices[:top_k]:
        article_id = article_ids[index]
        article = article_lookup[article_id]

        results.append({
            "article_id": article_id,
            "title": article["title"],
            "topic": article["topic"],
            "summary": article["summary"],
            "score": score,
        })

    return results


def retrieve_articles(
    query: str,
    top_k: int = 3,
) -> list[dict]:
    """Retrieve the most similar articles across the full knowledge base."""

    query = _validate_inputs(
        query,
        top_k,
    )

    embeddings, article_ids, article_lookup = (
        _load_retrieval_data()
    )

    candidate_indices = list(
        range(len(article_ids))
    )

    return _rank_articles(
        query,
        top_k,
        candidate_indices,
        embeddings,
        article_ids,
        article_lookup,
    )


def retrieve_articles_category_aware(
    query: str,
    top_k: int = 3,
) -> dict:
    """Retrieve articles using category filtering with global fallback."""

    query = _validate_inputs(
        query,
        top_k,
    )

    embeddings, article_ids, article_lookup = (
        _load_retrieval_data()
    )

    category_result = predict_category(
        query
    )

    predicted_category = category_result[
        "category"
    ]
    category_needs_review = category_result[
        "needs_review"
    ]

    if category_needs_review:
        candidate_indices = list(
            range(len(article_ids))
        )
        search_mode = "global_fallback"
    else:
        candidate_indices = [
            index
            for index, article_id in enumerate(article_ids)
            if article_lookup[article_id]["topic"]
            == predicted_category
        ]
        search_mode = "category_filtered"

    results = _rank_articles(
        query,
        top_k,
        candidate_indices,
        embeddings,
        article_ids,
        article_lookup,
    )

    return {
        "predicted_category": predicted_category,
        "category_confidence": category_result[
            "confidence"
        ],
        "category_needs_review": category_needs_review,
        "search_mode": search_mode,
        "results": results,
    }
