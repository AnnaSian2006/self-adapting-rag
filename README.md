# Self-Adapting RAG

A retrieval-augmented generation (RAG) system for enterprise knowledge bases that **measures its own answers**. It classifies each query, picks a retrieval strategy for it, checks that the answer is grounded in the retrieved sources, and logs the outcome. An adaptation engine and a drift detector are included as separate modules that work on those logs (see [Status](#status)). Everything runs locally on [Ollama](https://ollama.com).

Built and tested on a small slice of the BEIR **FiQA** financial QA dataset (a loader for NFCorpus is included too).

## Features

- **Query analysis and routing:** each query is classified (factual, comparative, reasoning or ambiguous) and routed to a retrieval strategy (dense, sparse or hybrid) with its own `top_k`.
- **Dense, sparse and hybrid retrieval:** dense vectors in Qdrant, BM25 for keyword matching, and a hybrid mode that merges both and de-duplicates by chunk.
- **Retrieval helpers:** HyDE (hypothetical-document embeddings), query rewriting when retrieval looks weak, a relevance critic that scores and filters chunks, graph-based multi-hop expansion over related chunks, and a semantic cache for repeated queries.
- **Context assembly:** near-duplicate removal and trimming to a character budget before generation.
- **Faithfulness verification:** after generation, an LLM check scores whether the answer is supported by the retrieved context.
- **Streaming generation** of answers.
- **Feedback logging:** completed retrieval/generation interactions (query type, strategy, `top_k`, relevance and faithfulness scores, answer, optional user feedback) are stored in SQLite. Cache hits return before logging.
- **Adaptation engine (optional):** reads the logs, scores each strategy per query type, and can update the strategy map passed into `RAGPipeline`.
- **Drift detection (standalone):** Population Stability Index (PSI) between reference corpus embeddings and recent query embeddings.
- **Evaluation:** BEIR loaders and a RAGAS-based runner.
- **Observability dashboard** built with Streamlit.

## How it works

```
query
  -> query analyzer + strategy router  (type, strategy, top_k)
  -> semantic cache hit for that route? -> return cached result
  -> retrieval  (dense | sparse | hybrid, optional HyDE, graph expansion)
  -> relevance critic  -> query rewriter + hybrid retry if retrieval is poor
  -> context assembler  (dedupe, trim to budget)
  -> generator  (Ollama LLM)
  -> faithfulness verifier
  -> feedback logger (SQLite)

Separate modules that read the logged data (not called by the pipeline yet):
  adaptation engine  (scores strategies per query type, proposes map updates)
  drift detector     (PSI on embeddings)
```

## Project structure

```
pipeline.py          End-to-end RAGPipeline (run(query, user_feedback))
ingestion/           loader (PDF, DOCX, HTML, text, BEIR), chunker, embedder (Ollama)
retrieval/           query_analyzer, strategy_router, retriever_pool (Qdrant + BM25),
                     hyde, query_rewriter, relevance_critic, graph_retriever, semantic_cache
generation/          context_assembler, generator, streaming_generator, faithfulness_verifier
adaptation/          feedback_logger, adaptation_engine, drift_detector
evaluation/          beir_loader (FiQA, NFCorpus), ragas_eval, results.json
dashboard/app.py     Streamlit observability dashboard
docker-compose.yml   Optional Qdrant / PostgreSQL services
```

## Tech stack

Python 3.10+, Ollama (`llama3` for generation, `nomic-embed-text` for embeddings), Qdrant, `rank-bm25`, LangChain, SQLAlchemy with SQLite, RAGAS, Streamlit, Hugging Face `datasets` (BEIR data).

## Setup

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com). Docker is optional (see below).

1. **Pull the models**

   ```bash
   ollama pull llama3
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ```

2. **Create your environment file**

   ```bash
   cp .env.example .env
   ```

3. **Install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -e .
   ```

By default the vector index runs **in memory** (`RetrieverPool(in_memory=True)`) and query logs go to a local SQLite file, so no Docker is needed. To use a Qdrant server instead, run `docker compose up -d qdrant` and create the pool with `RetrieverPool(in_memory=False)`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `llama3` | Generation model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Qdrant server (only if not in memory) |
| `QDRANT_COLLECTION` | `rag_chunks` | Collection name |
| `SQLITE_URL` | `sqlite:///ragdb.sqlite` | Query-log and feedback database |

## Usage

Run the demo (indexes the first 100 FiQA documents and answers three sample queries):

```bash
python pipeline.py
```

Use it in your own code:

```python
from ingestion.loader import load_directory
from ingestion.chunker import chunk_corpus
from ingestion.embedder import embed_chunks
from retrieval.retriever_pool import RetrieverPool
from retrieval.graph_retriever import GraphRetriever
from pipeline import RAGPipeline

docs = load_directory("path/to/documents")
chunks = embed_chunks(chunk_corpus(docs, strategy="adaptive"))

pool = RetrieverPool(in_memory=True)
pool.index(chunks)

graph = GraphRetriever()
graph.build(chunks)

pipeline = RAGPipeline(pool, graph_retriever=graph)
result = pipeline.run("What is the difference between a Roth IRA and a traditional IRA?")
print(result["answer"], result["faithfulness"])
pipeline.close()
```

Open the dashboard (it reads the logs written by the pipeline):

```bash
streamlit run dashboard/app.py
```

## Evaluation

```bash
python -m evaluation.ragas_eval
```

This indexes the first 200 FiQA documents, runs 20 FiQA queries through the pipeline, and writes `evaluation/results.json`. The latest saved run:

| Metric | Score |
| --- | --- |
| Faithfulness (LLM-verified, mean over logged queries) | 0.855 |
| Context relevance (mean over logged queries) | 0.773 |
| Top chunk score (mean over logged queries) | 0.838 |
| Context recall (RAGAS) | 0.167 |

**How to read these numbers.** They are a small-scale sanity check, not a FiQA benchmark result. The index holds only 200 of FiQA's documents. The first 20 queries selected by the runner have 0 known test-qrel entries in the downloaded FiQA qrels split, so the run has 0 known gold documents to retrieve. Faithfulness and relevance are scored by the local LLM and averaged over every query in the log database, not only the 20 evaluation queries. Standard retrieval metrics (nDCG, MRR) are not yet part of the evaluation runner.

## Status

- **The optional feedback loop can now be supplied to the pipeline.** Pass an `AdaptationEngine` to `RAGPipeline(..., adaptation_engine=engine)`; after `engine.run()` updates its strategy map, `route()` uses that map. With no engine supplied, routing remains unchanged and uses the fixed `STRATEGY_MAP` in `retrieval/strategy_router.py`. Semantic-cache entries are scoped by query type, strategy, and `top_k`, so adapted routing cannot reuse an answer generated with an older route. Likewise, `DriftDetector` is not called by the pipeline.
- Both modules have self-tests that run on simulated data: `python -m adaptation.adaptation_engine` and `python -m adaptation.drift_detector`.
- Next step: run `AdaptationEngine.run()` automatically on a schedule and run the drift check on a schedule.

## Notes

- All models run locally through Ollama, so no data leaves your machine.
- The adaptation engine only changes a strategy once it has enough logged samples for that query type.
- `.env` and the SQLite database are local files. Keep `.env` out of version control, and change the default password in `docker-compose.yml` before using the PostgreSQL service.
