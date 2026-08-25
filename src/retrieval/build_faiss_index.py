from src.retrieval.embedding_store import (
    load_embedding_store,
)
from src.retrieval.faiss_index import (
    DEFAULT_FAISS_INDEX_PATH,
    build_faiss_index,
    load_faiss_index,
    save_faiss_index,
)


def build_and_save_faiss_index() -> None:
    """Build, save, reload, and verify the KB FAISS index."""

    embeddings, article_ids = load_embedding_store()

    index = build_faiss_index(
        embeddings,
        article_ids,
    )
    save_faiss_index(
        index,
        DEFAULT_FAISS_INDEX_PATH,
    )

    load_faiss_index.cache_clear()
    loaded_index = load_faiss_index()

    if loaded_index.d != embeddings.shape[1]:
        raise RuntimeError(
            "loaded FAISS dimension does not match embeddings"
        )

    if loaded_index.ntotal != len(article_ids):
        raise RuntimeError(
            "loaded FAISS vector count does not match article IDs"
        )

    print("Index type: IndexFlatIP")
    print("Index dimension:", loaded_index.d)
    print("Index total vectors:", loaded_index.ntotal)
    print("Artifact path:", DEFAULT_FAISS_INDEX_PATH)
    print("Saved FAISS index reloaded successfully.")


if __name__ == "__main__":
    build_and_save_faiss_index()
