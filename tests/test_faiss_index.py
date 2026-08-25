import faiss
import numpy as np
import pytest

from src.retrieval.embedding_store import (
    save_embedding_store,
)
from src.retrieval.faiss_index import (
    build_faiss_index,
    load_faiss_index,
    save_faiss_index,
)


@pytest.fixture(autouse=True)
def clear_faiss_index_cache():
    load_faiss_index.cache_clear()
    yield
    load_faiss_index.cache_clear()


@pytest.fixture
def fake_embeddings():
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    article_ids = [
        "KB-001",
        "KB-002",
    ]

    return embeddings, article_ids


def test_builds_valid_index_flat_ip(fake_embeddings):
    embeddings, article_ids = fake_embeddings

    index = build_faiss_index(
        embeddings,
        article_ids,
    )

    assert isinstance(index, faiss.IndexFlatIP)
    assert index.d == 3
    assert index.ntotal == 2


def test_faiss_index_save_load_round_trip(
    tmp_path,
    fake_embeddings,
):
    embeddings, article_ids = fake_embeddings
    embeddings_path = tmp_path / "embeddings.npy"
    article_ids_path = tmp_path / "article_ids.json"
    index_path = tmp_path / "kb_faiss.index"

    save_embedding_store(
        embeddings,
        article_ids,
        embeddings_path,
        article_ids_path,
    )

    original_index = build_faiss_index(
        embeddings,
        article_ids,
    )
    save_faiss_index(
        original_index,
        index_path,
    )

    loaded_index = load_faiss_index(
        index_path,
        embeddings_path,
        article_ids_path,
    )

    assert loaded_index.d == original_index.d
    assert loaded_index.ntotal == original_index.ntotal


def test_row_and_article_id_mismatch_is_rejected():
    embeddings = np.zeros(
        (2, 3),
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="row count must match",
    ):
        build_faiss_index(
            embeddings,
            ["KB-001"],
        )


@pytest.mark.parametrize(
    ("invalid_value", "message"),
    [
        (np.nan, "NaN"),
        (np.inf, "infinite"),
    ],
)
def test_non_finite_embeddings_are_rejected(
    invalid_value,
    message,
):
    embeddings = np.array(
        [[1.0, invalid_value]],
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        build_faiss_index(
            embeddings,
            ["KB-001"],
        )


def test_persisted_index_is_cached(
    tmp_path,
    fake_embeddings,
    monkeypatch,
):
    embeddings, article_ids = fake_embeddings
    embeddings_path = tmp_path / "embeddings.npy"
    article_ids_path = tmp_path / "article_ids.json"
    index_path = tmp_path / "kb_faiss.index"

    save_embedding_store(
        embeddings,
        article_ids,
        embeddings_path,
        article_ids_path,
    )
    save_faiss_index(
        build_faiss_index(
            embeddings,
            article_ids,
        ),
        index_path,
    )

    original_read_index = faiss.read_index
    read_count = 0

    def count_index_loads(path):
        nonlocal read_count
        read_count += 1
        return original_read_index(path)

    monkeypatch.setattr(
        "src.retrieval.faiss_index.faiss.read_index",
        count_index_loads,
    )

    first_index = load_faiss_index(
        index_path,
        embeddings_path,
        article_ids_path,
    )
    second_index = load_faiss_index(
        index_path,
        embeddings_path,
        article_ids_path,
    )

    assert first_index is second_index
    assert read_count == 1
