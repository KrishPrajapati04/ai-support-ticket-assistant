import numpy as np
from sentence_transformers import SentenceTransformer

from src.retrieval.article_text import (
    load_articles_for_embedding,
)
from src.retrieval.embedding_store import (
    load_embedding_store,
    save_embedding_store,
)


MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)


def build_knowledge_base_embeddings() -> None:
    """Generate, persist, and verify knowledge-base embeddings."""

    articles = load_articles_for_embedding()

    article_ids = [
        article["article_id"]
        for article in articles
    ]

    article_texts = [
        article["embedding_text"]
        for article in articles
    ]

    model = SentenceTransformer(
        MODEL_NAME
    )

    embeddings = model.encode(
        article_texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(
        embeddings
    )

    save_embedding_store(
        embeddings,
        article_ids,
    )

    loaded_embeddings, loaded_article_ids = (
        load_embedding_store()
    )

    if loaded_embeddings.shape != embeddings.shape:
        raise RuntimeError(
            "loaded embedding shape does not match saved shape"
        )

    if not np.array_equal(
        loaded_embeddings,
        embeddings,
    ):
        raise RuntimeError(
            "loaded embeddings do not match saved embeddings"
        )

    if loaded_article_ids != article_ids:
        raise RuntimeError(
            "loaded article IDs do not match saved article IDs"
        )

    print("Articles embedded:", len(article_ids))
    print("Embedding shape:", loaded_embeddings.shape)
    print("Embedding dtype:", loaded_embeddings.dtype)
    print("Article IDs:", len(loaded_article_ids))
    print("First article ID:", loaded_article_ids[0])
    print("Last article ID:", loaded_article_ids[-1])
    print("Saved artifacts reloaded successfully.")


if __name__ == "__main__":
    build_knowledge_base_embeddings()
