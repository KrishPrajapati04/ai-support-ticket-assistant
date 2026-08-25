from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

from src.retrieval.embedding_store import (
    DEFAULT_ARTICLE_IDS_PATH,
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_EMBEDDINGS_PATH,
    load_embedding_store,
    validate_embedding_store,
)


DEFAULT_FAISS_INDEX_PATH = (
    DEFAULT_ARTIFACT_DIR
    / "kb_faiss.index"
)


def _prepare_faiss_embeddings(
    embeddings: np.ndarray,
    article_ids: list[str],
) -> np.ndarray:
    """Validate embeddings and return contiguous float32 FAISS input."""

    validate_embedding_store(
        embeddings,
        article_ids,
    )

    if not np.can_cast(
        embeddings.dtype,
        np.float32,
        casting="same_kind",
    ):
        raise ValueError(
            "embeddings must be compatible with float32"
        )

    faiss_embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )

    if not np.isfinite(faiss_embeddings).all():
        raise ValueError(
            "embeddings must contain only finite values"
        )

    if faiss_embeddings.shape[1] < 1:
        raise ValueError(
            "embedding dimension must be at least 1"
        )

    return faiss_embeddings


def validate_faiss_index(
    index,
    embeddings: np.ndarray,
    article_ids: list[str],
) -> None:
    """Verify index dimensions and row mapping against stored artifacts."""

    validate_embedding_store(
        embeddings,
        article_ids,
    )

    if index.d != embeddings.shape[1]:
        raise ValueError(
            "FAISS index dimension does not match embeddings"
        )

    if index.ntotal != embeddings.shape[0]:
        raise ValueError(
            "FAISS index vector count does not match embeddings"
        )

    if index.ntotal != len(article_ids):
        raise ValueError(
            "FAISS index vector count does not match article IDs"
        )


def build_faiss_index(
    embeddings: np.ndarray,
    article_ids: list[str],
):
    """Build an exact inner-product index from persisted embeddings."""

    faiss_embeddings = _prepare_faiss_embeddings(
        embeddings,
        article_ids,
    )

    index = faiss.IndexFlatIP(
        faiss_embeddings.shape[1]
    )
    index.add(faiss_embeddings)

    validate_faiss_index(
        index,
        faiss_embeddings,
        article_ids,
    )

    return index


def save_faiss_index(
    index,
    index_path: Path = DEFAULT_FAISS_INDEX_PATH,
) -> None:
    """Persist a FAISS index to disk."""

    index_path = Path(index_path)
    index_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    faiss.write_index(
        index,
        str(index_path),
    )


@lru_cache(maxsize=4)
def load_faiss_index(
    index_path: Path = DEFAULT_FAISS_INDEX_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    article_ids_path: Path = DEFAULT_ARTICLE_IDS_PATH,
):
    """Load and validate a persisted index against embedding artifacts."""

    embeddings, article_ids = load_embedding_store(
        embeddings_path,
        article_ids_path,
    )

    index = faiss.read_index(
        str(Path(index_path))
    )

    validate_faiss_index(
        index,
        embeddings,
        article_ids,
    )

    return index
