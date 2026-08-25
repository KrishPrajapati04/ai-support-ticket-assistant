import json

from src.retrieval.article_text import (
    DEFAULT_KB_PATH,
    build_article_text,
    load_articles_for_embedding,
)


def create_test_article():
    return {
        "article_id": "KB-999",
        "title": "Fixing Duplicate Charges",
        "topic": "secret_topic",
        "summary": "How to investigate duplicate customer charges.",
        "content": (
            "Review the billing history and compare "
            "the affected transactions."
        ),
        "tags": [
            "duplicate charge",
            "billing issue",
            "payment",
        ],
    }


def test_build_article_text_contains_semantic_fields():
    article = create_test_article()

    text = build_article_text(article)

    assert "Fixing Duplicate Charges" in text
    assert "duplicate customer charges" in text
    assert "Review the billing history" in text
    assert "duplicate charge" in text
    assert "billing issue" in text
    assert "payment" in text


def test_build_article_text_excludes_metadata_fields():
    article = create_test_article()

    text = build_article_text(article)

    assert "KB-999" not in text
    assert "secret_topic" not in text


def test_load_articles_for_embedding_returns_all_articles():
    articles = load_articles_for_embedding()

    assert len(articles) == 24


def test_every_loaded_article_has_embedding_text():
    articles = load_articles_for_embedding()

    for article in articles:
        assert "embedding_text" in article
        assert isinstance(
            article["embedding_text"],
            str,
        )
        assert article["embedding_text"].strip()


def test_original_json_is_not_modified():
    with open(
        DEFAULT_KB_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        original_articles = json.load(file)

    assert all(
        "embedding_text" not in article
        for article in original_articles
    )