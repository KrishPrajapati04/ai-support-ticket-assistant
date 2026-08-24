import json

import pytest

from src.knowledge_base.validator import (
    SUPPORTED_TOPICS,
    validate_knowledge_base,
)


def create_valid_article(
    article_id="KB-999",
    topic="alerts",
):
    return {
        "article_id": article_id,
        "title": "Example Support Article",
        "topic": topic,
        "summary": "Example article used for validator testing.",
        "content": "This is valid knowledge-base content used during testing.",
        "tags": [
            "example",
            "support",
        ],
    }


def write_kb_file(
    tmp_path,
    articles,
):
    file_path = tmp_path / "articles.json"

    file_path.write_text(
        json.dumps(articles),
        encoding="utf-8",
    )

    return file_path


def test_real_knowledge_base_is_valid():
    result = validate_knowledge_base()

    assert result["valid"] is True
    assert result["article_count"] == 24


def test_real_knowledge_base_has_three_articles_per_topic():
    result = validate_knowledge_base()

    assert set(result["topic_counts"]) == SUPPORTED_TOPICS

    for count in result["topic_counts"].values():
        assert count == 3


def test_invalid_topic_is_rejected(tmp_path):
    article = create_valid_article(
        topic="invalid_topic"
    )

    file_path = write_kb_file(
        tmp_path,
        [article],
    )

    with pytest.raises(
        ValueError,
        match="Unsupported topic",
    ):
        validate_knowledge_base(file_path)


def test_duplicate_article_ids_are_rejected(tmp_path):
    articles = [
        create_valid_article(
            article_id="KB-101"
        ),
        create_valid_article(
            article_id="KB-101"
        ),
    ]

    file_path = write_kb_file(
        tmp_path,
        articles,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate article IDs found",
    ):
        validate_knowledge_base(file_path)


def test_missing_required_field_is_rejected(tmp_path):
    article = create_valid_article()

    del article["summary"]

    file_path = write_kb_file(
        tmp_path,
        [article],
    )

    with pytest.raises(
        ValueError,
        match="invalid fields",
    ):
        validate_knowledge_base(file_path)


def test_empty_tags_are_rejected(tmp_path):
    article = create_valid_article()

    article["tags"] = []

    file_path = write_kb_file(
        tmp_path,
        [article],
    )

    with pytest.raises(
        ValueError,
        match="tags cannot be empty",
    ):
        validate_knowledge_base(file_path)


def test_invalid_article_id_is_rejected(tmp_path):
    article = create_valid_article(
        article_id="ARTICLE-1"
    )

    file_path = write_kb_file(
        tmp_path,
        [article],
    )

    with pytest.raises(
        ValueError,
        match="Invalid article_id",
    ):
        validate_knowledge_base(file_path)