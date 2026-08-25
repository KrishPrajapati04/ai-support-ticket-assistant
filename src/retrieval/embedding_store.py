import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ARTIFACT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "retrieval"
)

DEFAULT_EMBEDDINGS_PATH = (
    DEFAULT_ARTIFACT_DIR
    / "kb_embeddings.npy"
)

DEFAULT_ARTICLE_IDS_PATH = (
    DEFAULT_ARTIFACT_DIR
    / "kb_article_ids.json"
)


def validate_embedding_store(
    embeddings: np.ndarray,
    article_ids: list[str],
) -> None:
    """Validate that embeddings and article IDs form a safe row mapping."""

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("embeddings must be a NumPy array")

    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2D NumPy array")

    if not np.issubdtype(
        embeddings.dtype,
        np.number,
    ):
        raise ValueError("embeddings must contain numeric values")

    if not isinstance(article_ids, list):
        raise TypeError("article_ids must be a list")

    if embeddings.shape[0] != len(article_ids):
        raise ValueError(
            "embedding row count must match article ID count"
        )

    if len(article_ids) != len(set(article_ids)):
        raise ValueError("article IDs must be unique")

    if np.isnan(embeddings).any():
        raise ValueError("embeddings cannot contain NaN values")

    if np.isinf(embeddings).any():
        raise ValueError("embeddings cannot contain infinite values")


def save_embedding_store(
    embeddings: np.ndarray,
    article_ids: list[str],
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    article_ids_path: Path = DEFAULT_ARTICLE_IDS_PATH,
) -> None:
    """Validate and save the embedding matrix and ordered article IDs."""

    validate_embedding_store(
        embeddings,
        article_ids,
    )

    embeddings_path = Path(embeddings_path)
    article_ids_path = Path(article_ids_path)

    embeddings_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    article_ids_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        embeddings_path,
        embeddings,
        allow_pickle=False,
    )

    with open(
        article_ids_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            article_ids,
            file,
            indent=2,
        )


def load_embedding_store(
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    article_ids_path: Path = DEFAULT_ARTICLE_IDS_PATH,
) -> tuple[np.ndarray, list[str]]:
    """Load and validate the embedding matrix and ordered article IDs."""

    embeddings = np.load(
        Path(embeddings_path),
        allow_pickle=False,
    )

    with open(
        Path(article_ids_path),
        "r",
        encoding="utf-8",
    ) as file:
        article_ids = json.load(file)

    validate_embedding_store(
        embeddings,
        article_ids,
    )

    return embeddings, article_ids
