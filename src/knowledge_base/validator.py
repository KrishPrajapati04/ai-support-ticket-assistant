import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_KB_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "articles.json"
)

REQUIRED_FIELDS = {
    "article_id",
    "title",
    "topic",
    "summary",
    "content",
    "tags",
}

SUPPORTED_TOPICS = {
    "alerts",
    "attribution",
    "billing",
    "connectors",
    "dashboards",
    "northstar",
    "reports",
    "users_workspace",
}

ARTICLE_ID_PATTERN = re.compile(
    r"^KB-\d{3}$"
)


def validate_knowledge_base(
    file_path: Path = DEFAULT_KB_PATH,
) -> dict:
    """
    Validate the structure and content of the
    knowledge-base JSON file.
    """

    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as file:
        articles = json.load(file)

    if not isinstance(articles, list):
        raise ValueError(
            "Knowledge base must contain a JSON list."
        )

    article_ids = []

    for index, article in enumerate(articles):
        if not isinstance(article, dict):
            raise ValueError(
                f"Article at index {index} must be an object."
            )

        if set(article.keys()) != REQUIRED_FIELDS:
            raise ValueError(
                f"Article at index {index} has invalid fields."
            )

        article_id = article["article_id"]

        if not isinstance(article_id, str):
            raise ValueError(
                "article_id must be a string."
            )

        if not ARTICLE_ID_PATTERN.fullmatch(article_id):
            raise ValueError(
                f"Invalid article_id: {article_id}"
            )

        article_ids.append(article_id)

        if article["topic"] not in SUPPORTED_TOPICS:
            raise ValueError(
                f"Unsupported topic in {article_id}: "
                f"{article['topic']}"
            )

        for field in [
            "title",
            "summary",
            "content",
        ]:
            value = article[field]

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(
                    f"{field} must be a non-empty string "
                    f"in {article_id}."
                )

        tags = article["tags"]

        if not isinstance(tags, list):
            raise ValueError(
                f"tags must be a list in {article_id}."
            )

        if not tags:
            raise ValueError(
                f"tags cannot be empty in {article_id}."
            )

        if not all(
            isinstance(tag, str) and tag.strip()
            for tag in tags
        ):
            raise ValueError(
                f"All tags must be non-empty strings "
                f"in {article_id}."
            )

    duplicate_ids = {
        article_id
        for article_id in article_ids
        if article_ids.count(article_id) > 1
    }

    if duplicate_ids:
        raise ValueError(
            "Duplicate article IDs found: "
            + ", ".join(sorted(duplicate_ids))
        )

    topic_counts = {
        topic: 0
        for topic in SUPPORTED_TOPICS
    }

    for article in articles:
        topic_counts[article["topic"]] += 1

    return {
        "valid": True,
        "article_count": len(articles),
        "topic_counts": dict(
            sorted(topic_counts.items())
        ),
    }


if __name__ == "__main__":
    result = validate_knowledge_base()

    print("Knowledge base valid:", result["valid"])
    print("Articles:", result["article_count"])
    print("Topic counts:")

    for topic, count in result["topic_counts"].items():
        print(f"  {topic}: {count}")