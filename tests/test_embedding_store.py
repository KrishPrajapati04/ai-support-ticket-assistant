import json

import numpy as np
import pytest

from src.retrieval.embedding_store import (
    load_embedding_store,
    save_embedding_store,
)


def write_test_artifacts(
    tmp_path,
    embeddings,
    article_ids,
):
    embeddings_path = (
        tmp_path
        / "kb_embeddings.npy"
    )
    article_ids_path = (
        tmp_path
        / "kb_article_ids.json"
    )

    np.save(
        embeddings_path,
        embeddings,
        allow_pickle=False,
    )

    article_ids_path.write_text(
        json.dumps(article_ids),
        encoding="utf-8",
    )

    return embeddings_path, article_ids_path


def test_save_load_round_trip(tmp_path):
    embeddings = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=np.float32,
    )
    article_ids = [
        "KB-001",
        "KB-002",
    ]

    embeddings_path = (
        tmp_path
        / "kb_embeddings.npy"
    )
    article_ids_path = (
        tmp_path
        / "kb_article_ids.json"
    )

    save_embedding_store(
        embeddings,
        article_ids,
        embeddings_path,
        article_ids_path,
    )

    loaded_embeddings, loaded_ids = (
        load_embedding_store(
            embeddings_path,
            article_ids_path,
        )
    )

    assert np.array_equal(
        loaded_embeddings,
        embeddings,
    )
    assert loaded_embeddings.dtype == np.float32
    assert loaded_ids == article_ids


def test_load_rejects_non_2d_embeddings(tmp_path):
    paths = write_test_artifacts(
        tmp_path,
        np.array(
            [0.1, 0.2],
            dtype=np.float32,
        ),
        ["KB-001"],
    )

    with pytest.raises(
        ValueError,
        match="embeddings must be a 2D",
    ):
        load_embedding_store(*paths)


def test_load_rejects_row_count_mismatch(tmp_path):
    paths = write_test_artifacts(
        tmp_path,
        np.zeros(
            (2, 3),
            dtype=np.float32,
        ),
        ["KB-001"],
    )

    with pytest.raises(
        ValueError,
        match="row count must match",
    ):
        load_embedding_store(*paths)


def test_load_rejects_duplicate_article_ids(tmp_path):
    paths = write_test_artifacts(
        tmp_path,
        np.zeros(
            (2, 3),
            dtype=np.float32,
        ),
        ["KB-001", "KB-001"],
    )

    with pytest.raises(
        ValueError,
        match="article IDs must be unique",
    ):
        load_embedding_store(*paths)


def test_load_rejects_nan_embedding(tmp_path):
    paths = write_test_artifacts(
        tmp_path,
        np.array(
            [[0.1, np.nan]],
            dtype=np.float32,
        ),
        ["KB-001"],
    )

    with pytest.raises(
        ValueError,
        match="cannot contain NaN",
    ):
        load_embedding_store(*paths)


def test_load_rejects_infinite_embedding(tmp_path):
    paths = write_test_artifacts(
        tmp_path,
        np.array(
            [[0.1, np.inf]],
            dtype=np.float32,
        ),
        ["KB-001"],
    )

    with pytest.raises(
        ValueError,
        match="cannot contain infinite",
    ):
        load_embedding_store(*paths)
