# ⚡ Nerd Bot

A chatbot that answers questions about the Harry Potter universe using the text of the fan-written [Harry Potter Wiki](https://harrypotter.fandom.com). It runs entirely on my own computer: the search, the database and the language model.

It is a RAG system (retrieval-augmented generation): for every question it first searches 24,647 wiki articles, then gives the best passages to a language model, which writes the answer from them.

## Why not just ask the language model?

A small model has heard of Harry Potter, but it makes up the details. These are real answers from the same model, with and without the wiki:

| Question | Model alone | With the wiki |
|---|---|---|
| What house is Luna in? | ❌ "Luna Longbottom is in the House of Hufflepuff." | ✅ "Luna Lovegood was Sorted into Ravenclaw House at Hogwarts." |
| What is the core of Harry's wand? | ❌ "Harry's wand has a core of dragon heartstring." | ✅ "The core of Harry's wand is a phoenix feather." |
| What are cockroach clusters? | ❌ "…a type of magical creature […] known for their ability to fly…" | ✅ "…sweets made of cockroaches, shaped like peanuts, sold at Honeydukes in Hogsmeade." |

## How it works

```mermaid
flowchart TD
    subgraph once["Prepared once"]
        A[Wiki dump<br/>471 MB of XML] --> B[Clean articles<br/>24,647]
        B --> C[Chunks of 800 characters<br/>95,295]
        C --> D[BGE-large<br/>text to vectors]
        D --> E[(ChromaDB)]
    end
    subgraph question["For every question"]
        Q[Question] --> F[BGE-large<br/>question to vector]
        F --> G[10 closest chunks]
        G --> H[Prompt:<br/>chunks + question]
        H --> I[Qwen3-4B<br/>in 4 bits]
        I --> J[Answer with links<br/>to the wiki pages]
    end
    E --> G
```

- **Cleaning:** wiki markup is turned into plain text. The infoboxes (the fact tables next to an article) are kept, because they hold many of the answers.
- **Chunks:** each one starts with the title of its article, so a sentence like "He was sorted into…" still says who it is about.
- **Language model:** it is told to use only the wiki text, and to say that it doesn't know when the answer is not there.

## What I tested

Every decision has its own notebook, with the numbers and an outcome.

| Question | Result | Notebook |
|---|---|---|
| Which embedding model and chunk size? | BGE-large with 800-character chunks: an expected page in the top 5 for 98% of 40 questions. Smaller models came close. | [embedding_comparison](embedding_comparison.ipynb) |
| Did my cleaning lose pages? | Yes, 738 short ones. I recovered 721, and nothing else got worse. | [collection_check](collection_check.ipynb) |
| Does ChromaDB's approximate search miss chunks? | Rarely: it returned 98.8% of the true top 10, compared with an exact search in FAISS. | [exact_vs_approximate](exact_vs_approximate.ipynb) |
| Does keyword search (BM25) help? | On my 40 questions it was a tie. | [bm25](bm25.ipynb) |
| Does it do more good than harm? | With 50 results from each search, the gain on normal questions could be luck. | [bm25_good_or_harm](bm25_good_or_harm.ipynb) |
| And with a shorter BM25 list? | **Yes, clearly**, with 30 results from the vectors and 3 from BM25. | [bm25_weighted](bm25_weighted.ipynb) |

### The BM25 test

My first examples of BM25 helping were picked by hand, so they proved little. For a fair test I took random chunks from the wiki, let the language model write questions about them, and counted what adding BM25 changed in the first 10 results:

- **Good:** the right chunk was missing, and BM25 brought it in.
- **Harm:** the right chunk was there, and BM25 pushed it out.

I fixed the rule before seeing any numbers: the difference had to be more than 2 × √(good + harm), so that it is unlikely to be luck. I chose the setup on 300 chunks and judged it on 600 new ones:

| 600 new questions of each kind | Vectors alone | With BM25 | Good | Harm |
|---|---|---|---|---|
| Normal questions | 86.8% | **91.5%** | 32 | 4 |
| Questions that describe without naming | 56.3% | **64.5%** | 59 | 10 |

The percentages show how often the exact chunk behind the question was in the first 10. Another chunk may also hold the answer, so they are useful for comparing the two searches, not as the accuracy of the bot.

## Run it

You need an NVIDIA GPU with about 5 GB of free memory, and around 11 GB of disk space for the models and the data, plus the Python packages. I use Python 3.12 and an RTX 5060 with 8 GB, on Linux (WSL2).

1. Install the packages:

   ```bash
   pip install torch transformers accelerate bitsandbytes sentence-transformers chromadb \
       langchain-text-splitters py7zr requests pandas streamlit jupyter
   ```

   The notebooks about search also need `bm25s PyStemmer faiss-cpu`.

2. Run [harry_potter_bot.ipynb](harry_potter_bot.ipynb) from top to bottom. It downloads the wiki, builds the database and asks a few questions. This took about 10 minutes on my computer, without the model downloads.

3. Start the demo:

   ```bash
   cd demo
   streamlit run app.py
   ```

The demo shows the wiki passages behind each answer, and can also show what the model says without them. The database and the models load on the first visit.

## Limits and next steps

- **BM25 is tested but not yet in the bot.** Adding it to the main notebook and the demo is the next step.
- **I measured the search, not the final answers.** The model can still misread a good passage.
- **Each question stands alone.** The bot does not remember the conversation.
- **Later:** a reranker, and more fandoms, such as The Lord of the Rings, so that it can answer questions across them.

## Credits and licence

The wiki text was written by the contributors of the [Harry Potter Wiki](https://harrypotter.fandom.com) and is available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). This repository does not contain the wiki dump or the database, only short extracts in the notebook results. I cleaned the text and split it into chunks; the extracts stay under the same licence.

This is an unofficial, non-commercial learning project. It is not affiliated with or endorsed by J.K. Rowling, Warner Bros. or Fandom. Harry Potter and its characters belong to their respective owners.
