"""Vector store + retriever.

- With OPENAI_API_KEY set: OpenAI embeddings in a FAISS index.
- Without a key: a local TF-IDF retriever, so the app and tests run offline.
"""
import os

from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:
    """Small offline retriever with the same `invoke(query)` interface as LangChain retrievers."""

    def __init__(self, chunks: list[Document], k: int = 4):
        self.chunks, self.k = chunks, k
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.page_content for c in chunks])

    def invoke(self, query: str) -> list[Document]:
        scores = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        top = scores.argsort()[::-1][: self.k]
        return [self.chunks[i] for i in top if scores[i] > 0]


def build_retriever(chunks: list[Document], k: int = 4, use_openai: bool | None = None):
    if use_openai is None:
        use_openai = bool(os.getenv("OPENAI_API_KEY"))
    if not use_openai:
        return TfidfRetriever(chunks, k), "tfidf"
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    store = FAISS.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
    return store.as_retriever(search_kwargs={"k": k}), "openai+faiss"
