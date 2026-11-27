from pathlib import Path

from rag.chain import answer_extractive, format_context
from rag.ingest import chunk, load_file
from rag.retriever import TfidfRetriever

SAMPLES = Path(__file__).resolve().parents[1] / "sample_docs"


def _chunks():
    docs = [d for p in sorted(SAMPLES.glob("*.txt")) for d in load_file(p)]
    return chunk(docs, size=300, overlap=50)


def test_chunks_keep_source_metadata():
    chunks = _chunks()
    assert len(chunks) > 5
    assert all("source" in c.metadata for c in chunks)


def test_retriever_finds_the_right_chunk():
    top = TfidfRetriever(_chunks(), k=3).invoke("What is the CET1 ratio?")
    assert any("12.8%" in d.page_content for d in top)


def test_extractive_answer_cites_source():
    top = TfidfRetriever(_chunks(), k=3).invoke("What interest rate is on the line of credit?")
    reply = answer_extractive("What interest rate is on the line of credit?", top)
    assert "9.9%" in reply and "[personal_budget_notes.txt]" in reply


def test_unanswerable_question():
    assert "couldn't find" in answer_extractive("anything", [])


def test_context_includes_citations():
    ctx = format_context(_chunks()[:2])
    assert ctx.startswith("[")
