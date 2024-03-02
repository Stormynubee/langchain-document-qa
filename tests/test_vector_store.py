import math

import pytest

from vector_store import HashingEmbedder, VectorStore


def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder(dimensions=128)
    first = embedder.embed("The capital of France is Paris.")
    second = HashingEmbedder(dimensions=128).embed("The capital of France is Paris.")
    assert first == second
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0, rel_tol=1e-9)
    assert first != embedder.embed("Baking bread at home requires flour.")
    assert embedder.embed("") == [0.0] * 128


def test_similarity_search_ranks_relevant_documents_first():
    store = VectorStore()
    texts = [
        "Paris is the capital of France and sits on the Seine river.",
        "To bake bread you need flour, water, yeast, and salt.",
        "Python lists support indexing, slicing, and iteration.",
        "The stock market fell sharply during the financial crisis.",
    ]
    store.add_texts(texts)
    results = store.similarity_search_with_score("What is the capital city of France?", k=2)
    assert results[0][0] == texts[0]
    assert results[0][1] > results[1][1]
    assert store.similarity_search("How do Python lists work?", k=1) == [texts[2]]


def test_similarity_search_respects_k_and_empty_inputs():
    store = VectorStore()
    assert store.similarity_search("anything") == []
    store.add_texts(["alpha", "beta", "gamma"])
    assert len(store) == 3
    assert len(store.similarity_search("alpha", k=2)) == 2
    assert len(store.similarity_search("alpha", k=10)) == 3
    assert store.similarity_search("alpha", k=0) == []
    assert store.similarity_search("!!!", k=2) == []


def test_add_texts_skips_blank_texts_and_rejects_non_strings():
    store = VectorStore()
    store.add_texts(["valid text", "", "   "])
    assert store.texts == ["valid text"]
    with pytest.raises(TypeError):
        store.add_texts([123])


def test_custom_embedder_can_be_injected():
    def embedder(text):
        return [float("cat" in text), float("dog" in text)]

    store = VectorStore(embedder=embedder)
    store.add_texts(["cat story", "dog story"])
    assert store.similarity_search("cat", k=1) == ["cat story"]
    assert store.similarity_search("dog", k=1) == ["dog story"]
