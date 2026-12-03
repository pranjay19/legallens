from legallens.chunker import chunk_page_text
from legallens.vector_store import PolicyVectorStore


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Simple deterministic 3D vectors based on domain keywords."""
    vectors: list[list[float]] = []
    for t in texts:
        low = t.lower()
        termination = 1.0 if ("notice" in low or "terminat" in low) else 0.0
        privacy = 1.0 if ("privacy" in low or "data" in low) else 0.0
        leave = 1.0 if ("leave" in low or "annual" in low) else 0.0
        vectors.append([termination, privacy, leave])
    return vectors


def test_add_and_query_chunks_returns_best_page_match():
    store = PolicyVectorStore(collection_name="test_legal", embedding_fn=fake_embed)
    c1 = chunk_page_text("contract.pdf", 2, "Termination requires 30 days written notice.", chunk_size=200, overlap=20)
    c2 = chunk_page_text("privacy.pdf", 5, "Personal data is stored securely in Australia.", chunk_size=200, overlap=20)

    added = store.add_chunks(c1 + c2)
    assert added == 2

    hits = store.query("What is the termination notice period?", top_k=1)
    assert len(hits) == 1
    assert hits[0].document_name == "contract.pdf"
    assert hits[0].page_number == 2