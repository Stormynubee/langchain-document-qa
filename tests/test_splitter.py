import pytest

from splitter import split_text


def test_empty_text_returns_no_chunks():
    assert split_text("") == []
    assert split_text("   \n\n ") == []


def test_short_text_is_returned_as_single_chunk():
    assert split_text("  hello world  ", chunk_size=100, chunk_overlap=10) == ["hello world"]


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 20)],
)
def test_invalid_parameters(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_chunks_respect_size_and_cover_text():
    text = " ".join(f"word{index}" for index in range(120))
    chunks = split_text(text, chunk_size=80, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 80 for chunk in chunks)
    assert chunks[0].startswith("word0")
    assert chunks[-1].endswith("word119")


def test_recursive_split_prefers_paragraph_boundaries():
    paragraphs = [
        "First paragraph has a short sentence.",
        "Second paragraph has another sentence.",
        "Third paragraph finishes the document.",
    ]
    text = "\n\n".join(paragraphs)
    chunks = split_text(text, chunk_size=50, chunk_overlap=0)
    assert chunks == paragraphs


def test_falls_back_to_hard_split_for_long_tokens():
    text = "a" * 25
    chunks = split_text(text, chunk_size=10, chunk_overlap=2)
    assert [len(chunk) for chunk in chunks] == [10, 10, 5]


def test_overlap_exists_between_adjacent_chunks():
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    chunks = split_text(text, chunk_size=30, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 30 for chunk in chunks)
    assert chunks[1].split()[0] in chunks[0].split()


def test_custom_separators():
    text = "one|two|three|four|five|six"
    chunks = split_text(text, chunk_size=14, chunk_overlap=0, separators=["|", ""])
    assert all(len(chunk) <= 14 for chunk in chunks)
    assert chunks[0].startswith("one|")
