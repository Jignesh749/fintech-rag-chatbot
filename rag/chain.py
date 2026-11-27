"""Answer questions from retrieved chunks, with citations."""
import os
import re

from langchain_core.documents import Document

SYSTEM_PROMPT = """You are a careful financial document assistant.
Answer ONLY from the context below. If the answer is not in the context, say
"I couldn't find that in your documents." Quote exact figures, and cite the
source file in square brackets after each fact, e.g. [report.pdf p.3].

Context:
{context}"""


def format_context(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        ref = d.metadata.get("source", "doc")
        if "page" in d.metadata:
            ref += f" p.{d.metadata['page']}"
        parts.append(f"[{ref}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def answer_with_llm(question: str, docs: list[Document], model: str = "gpt-4o-mini") -> str:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
    chain = prompt | ChatOpenAI(model=model, temperature=0)
    return chain.invoke({"context": format_context(docs), "question": question}).content


def answer_extractive(question: str, docs: list[Document]) -> str:
    """Offline fallback: return the sentences that best overlap the question."""
    if not docs:
        return "I couldn't find that in your documents."
    q_words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
    best = []
    for d in docs:
        for sent in re.split(r"(?<=[.!?])\s+", d.page_content):
            overlap = len(q_words & set(re.findall(r"[a-z0-9]+", sent.lower())))
            if overlap:
                best.append((overlap, sent.strip(), d.metadata.get("source", "doc")))
    if not best:
        return "I couldn't find that in your documents."
    best.sort(key=lambda t: -t[0])
    return " ".join(f"{s} [{src}]" for _, s, src in best[:2])


def answer(question: str, docs: list[Document]) -> str:
    if os.getenv("OPENAI_API_KEY"):
        return answer_with_llm(question, docs)
    return answer_extractive(question, docs)
