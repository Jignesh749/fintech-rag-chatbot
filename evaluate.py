"""Measure retrieval quality on a small labelled question set.

Usage:  python evaluate.py            (offline TF-IDF retriever)
        OPENAI_API_KEY=... python evaluate.py   (OpenAI embeddings + FAISS, and LLM answers)
"""
import json
from pathlib import Path

from rag.chain import answer
from rag.ingest import chunk, load_file
from rag.retriever import build_retriever

ROOT = Path(__file__).resolve().parent


def main(k: int = 3, chunk_size: int = 300):
    docs = [d for p in sorted((ROOT / "sample_docs").glob("*")) for d in load_file(p)]
    chunks = chunk(docs, size=chunk_size, overlap=50)
    retriever, mode = build_retriever(chunks, k=k)
    qa = json.loads((ROOT / "eval" / "qa.json").read_text())

    hits, answered = 0, 0
    for item in qa:
        got = retriever.invoke(item["question"])
        if any(item["expected"] in c.page_content for c in got):
            hits += 1
        if item["expected"] in answer(item["question"], got):
            answered += 1
    result = {
        "retriever": mode,
        "chunks_indexed": len(chunks),
        "questions": len(qa),
        f"hit_rate_at_{k}": round(hits / len(qa), 3),
        "answer_contains_expected": round(answered / len(qa), 3),
    }
    print(json.dumps(result, indent=2))
    (ROOT / "eval" / f"results_{mode}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
