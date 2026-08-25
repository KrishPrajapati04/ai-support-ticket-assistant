import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_KB_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "articles.json"
)


def build_article_text(article: dict) -> str:
    """
    Convert a knowledge-base article into the text
    representation used for semantic embeddings.

    The article ID and topic are intentionally excluded
    because they are metadata rather than semantic content.
    """

    title = article["title"].strip()
    summary = article["summary"].strip()
    content = article["content"].strip()

    tags = [
        tag.strip()
        for tag in article["tags"]
        if tag.strip()
    ]

    tags_text = ", ".join(tags)

    return (
        f"Title: {title}\n"
        f"Summary: {summary}\n"
        f"Content: {content}\n"
        f"Keywords: {tags_text}"
    )

def load_articles_for_embedding(
    file_path: Path = DEFAULT_KB_PATH,
) -> list[dict]:
    """
    Load KB articles and attach an embedding_text field
    to each article.
    """

    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as file:
        articles = json.load(file)

    prepared_articles = []

    for article in articles:
        prepared_article = article.copy()

        prepared_article["embedding_text"] = (
            build_article_text(article)
        )

        prepared_articles.append(
            prepared_article
        )

    return prepared_articles

if __name__ == "__main__":
    articles = load_articles_for_embedding()

    print(
        "Articles prepared:",
        len(articles)
    )

    print(
        "\nFirst article ID:",
        articles[0]["article_id"]
    )

    print(
        "\nEmbedding text:\n"
    )

    print(
        articles[0]["embedding_text"]
    )