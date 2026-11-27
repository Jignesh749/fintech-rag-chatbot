# FinTech RAG Chatbot

Upload your own financial documents (annual reports, statements, budgets; TXT or PDF) and ask questions in plain English. The chatbot finds the relevant passages and answers **only from your documents, with citations**, instead of making numbers up.

## How it works

```
 PDF / TXT ──► load + split into ~600-char chunks (with overlap)
                    │
                    ▼
        embed chunks ──► FAISS vector index
                    │
 question ──► retrieve top-k chunks ──► GPT-4o-mini with a strict prompt
                                         "answer only from context, cite sources"
                    │
                    ▼
            answer + [source.pdf p.3] citations + expandable source passages
```

- **LangChain** for loading, chunking (`RecursiveCharacterTextSplitter`), prompts and the LLM call
- **OpenAI** `text-embedding-3-small` embeddings and `gpt-4o-mini` (temperature 0) for answers
- **FAISS** for fast similarity search
- **Streamlit** chat UI with file upload and a "Sources" panel for every answer
- **Offline mode:** with no API key, it switches to a TF-IDF retriever and returns the best-matching sentences, so anyone can try the app and run the tests for free.

## Guardrails against hallucination

- The system prompt tells the model to answer only from retrieved context and to say *"I couldn't find that in your documents"* otherwise.
- Every fact must be cited with its source file and page.
- Temperature 0 keeps answers deterministic.
- The retrieved passages are shown under each answer, so users can check them.

## Evaluation

`evaluate.py` runs 12 labelled questions about the two sample documents and checks whether the correct figure was retrieved and whether it appears in the answer.

| Mode | Chunks | Hit rate @3 | Answer contains the right figure |
|---|---|---|---|
| Offline (TF-IDF + extractive) | 13 | 100% | 83% |

Run `OPENAI_API_KEY=... python evaluate.py` to score the full embedding + GPT pipeline the same way.

> The sample documents in `sample_docs/` are **fictional** (a made-up bank's quarterly report and personal budget notes), written to demo the app without sharing real financial data.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # paste an OpenAI key in the sidebar, or use offline mode
pytest -q
python evaluate.py
```

## Project structure

```
├── rag/
│   ├── ingest.py      # TXT/PDF loading + chunking with source/page metadata
│   ├── retriever.py   # OpenAI embeddings + FAISS, or offline TF-IDF
│   └── chain.py       # grounded prompt, LLM answer, extractive fallback
├── app.py             # Streamlit chat app
├── evaluate.py        # retrieval + answer evaluation
├── eval/qa.json       # labelled questions
├── sample_docs/       # fictional demo documents
└── tests/
```

## Ideas for next steps

Hybrid search (BM25 + embeddings), a re-ranker, table extraction for financial statements, and conversation memory for follow-up questions.

## Tech stack

Python · LangChain · OpenAI API · FAISS · Streamlit · scikit-learn · pypdf · pytest

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
