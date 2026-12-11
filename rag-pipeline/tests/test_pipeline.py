from rag.chunker import chunk_documents, split_sentences
from rag.loader import Document
from rag.pipeline import RAGPipeline


def test_split_sentences():
    assert split_sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]


def test_chunks_respect_size_and_overlap():
    doc = Document(" ".join(f"Sentence number {i} is here." for i in range(50)), "d.md")
    chunks = chunk_documents([doc], max_words=20, overlap=1)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 25 for c in chunks)
    assert chunks[0].text.split(". ")[-1] in chunks[1].text  # overlap carried over


def test_end_to_end_retrieval(tmp_path):
    rag = RAGPipeline(str(tmp_path / "index"), embedder="tfidf")
    assert rag.ingest("data/docs") > 0
    rag.load()
    top_chunk, _ = rag.retrieve("What does triplet loss do?", k=1)[0]
    assert top_chunk.source == "re_identification.md"
    assert "answer" in rag.ask("What is FGSM?")
