import pytest

from legallens.chunker import chunk_page_text


def test_chunk_page_text_preserves_metadata_and_overlap():
    text = "A" * 1200
    chunks = chunk_page_text("policy.pdf", page_number=2, text=text, chunk_size=500, overlap=100)

    # Step is 400: [0:500], [400:900], [800:1200] -> 3 chunks
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "policy.pdf::p2::c0"
    assert chunks[0].page_number == 2
    assert chunks[1].chunk_index == 1
    assert len(chunks[0].text) == 500
    assert len(chunks[2].text) == 400


def test_chunk_page_text_skips_blank_text():
    assert chunk_page_text("empty.pdf", page_number=1, text="   \n\t  ") == []


def test_chunk_page_text_rejects_bad_overlap():
    with pytest.raises(ValueError, match="overlap"):
        chunk_page_text("doc.pdf", page_number=1, text="Some text", chunk_size=200, overlap=200)