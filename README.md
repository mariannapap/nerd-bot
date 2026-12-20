# Nerd Bot

A RAG chatbot over a fan wiki (24,647 articles, 95,295 chunks), running fully on a local 8 GB GPU.

```mermaid
flowchart LR
    A[Wiki dump] --> B[Clean + chunk] --> C[BGE-large] --> D[(ChromaDB)]
    Q[Question] --> E[BGE-large] --> F[Top 10 chunks] --> G[Qwen3-4B] --> H[Answer + sources]
    D --> F
```

## Stack

- **Embeddings:** `BAAI/bge-large-en-v1.5`
- **Vector store:** ChromaDB (HNSW, cosine)
- **LLM:** `Qwen/Qwen3-4B`, 4-bit NF4
- **Chunking:** 800 characters, 100 overlap, article title prepended
- **UI:** Streamlit

## Experiments

| Notebook | Result |
|---|---|
| [embedding_comparison](embedding_comparison.ipynb) | BGE-large chosen over 4 models: expected page in the top 5 for 98% of 40 questions, on a subset of about 1,000 articles |
| [collection_check](collection_check.ipynb) | 721 pages lost in cleaning recovered. On the full index, the top 5 contains the answer word for 40 of 40 questions and the expected page for 30 |
| [exact_vs_approximate](exact_vs_approximate.ipynb) | HNSW returns 98.8% of the exact top 10 (FAISS) |
| [bm25](bm25.ipynb), [bm25_good_or_harm](bm25_good_or_harm.ipynb) | Hybrid search with 50 + 50 candidates: no significant gain on normal questions |
| [bm25_weighted](bm25_weighted.ipynb) | Hybrid search with 30 vector + 3 BM25 candidates, merged with RRF: recall@10 from 86.8% to **91.5%** on 600 held-out LLM-written questions (normal phrasing) |

Hybrid search is evaluated but not yet integrated in the bot.

## Run

Needs an NVIDIA GPU with about 5 GB of free memory. Developed with Python 3.12.

```bash
pip install torch transformers accelerate bitsandbytes sentence-transformers chromadb \
    langchain-text-splitters py7zr requests pandas streamlit jupyter
```

1. Run [harry_potter_bot.ipynb](harry_potter_bot.ipynb) to download the data and build the index.
2. `cd demo && streamlit run app.py`

The BM25 and FAISS notebooks also need `bm25s PyStemmer faiss-cpu`.

## Data

Text from the [Harry Potter Wiki](https://harrypotter.fandom.com) by its contributors, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), cleaned and chunked. Only short extracts are included, in the notebook outputs, under the same licence. Quotes from the books, films and games inside them belong to their owners and are not covered by it.

Harry Potter names and characters belong to J.K. Rowling and Warner Bros. This is an unofficial, non-commercial project, not affiliated with or endorsed by them or Fandom.
