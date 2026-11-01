# GraphRAG vs vector RAG

**When does a knowledge graph actually beat vector search, and what does it cost?** Five retrieval pipelines, one corpus, one question set, one LLM, measured on answer quality, retrieval recall, latency and indexing cost.

> Status: Phase 0 done (architecture, CLI, evaluation core, Neo4j setup). Pipelines come next. See [docs/architecture.md](docs/architecture.md).

## Why

Most GraphRAG posts show one impressive answer. Few compare it fairly against a *strong* vector baseline on the same data. This project does that, and ends with a plain table and a decision guide: use a graph when …, skip it when ….

## The five pipelines

Every pipeline uses the same documents, the same embedding model and the same answering LLM, so only retrieval changes.

| # | Pipeline | How it retrieves |
| --- | --- | --- |
| 1 | Naive vector RAG | Fixed-size chunks, dense top-k |
| 2 | Strong vector RAG | Semantic chunking, hybrid BM25 + dense, cross-encoder rerank |
| 3 | GraphRAG local | LLM extracts entities and relations into Neo4j, with entity resolution; retrieves an entity's neighbourhood plus its source chunks |
| 4 | GraphRAG global | Leiden communities over the graph, an LLM summary per community; answers broad "what are the main themes" questions |
| 5 | Hybrid | Vector hits seed the graph, then personalised PageRank expands to connected passages (HippoRAG-style) |

## Data

* **Multi-hop questions**, where graphs should help: a fixed sample of MuSiQue or 2WikiMultiHopQA with gold supporting paragraphs.
* **Global questions**, where vector search struggles: corpus-wide summary questions, judged pairwise as in the Microsoft GraphRAG paper.
* **Simple lookups**, where graphs should not be needed: a control set.

Only public datasets.

## Metrics

| What | How |
| --- | --- |
| Answer quality | Exact match and F1 on short answers; an LLM judge, checked against a small set of hand labels |
| Faithfulness | Is every claim backed by the retrieved text? |
| Retrieval | Recall@k of the gold supporting paragraphs |
| Speed | p50 and p95 query latency |
| Cost | Indexing time, tokens and dollars; tokens per query |

## Stack

* **Neo4j** (Docker) for the graph and its vector index; Graph Data Science for Leiden communities.
* GPT-4o mini (OpenAI) for extraction, summaries, answers and judging; OpenAI `text-embedding-3-small` for embeddings. Every call is cached on disk, so reruns cost nothing.
* Python, one CLI: `index`, `ask`, `eval`, `report`.
* **Obsidian export:** `export --obsidian` writes the extracted graph as a vault (one note per entity, `[[links]]` for relations), so you can explore it in Obsidian's graph view.

## Quick start

Needs Python 3.11+, Docker and an OpenAI API key.

```bash
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                                 # then set NEO4J_PASSWORD and OPENAI_API_KEY
docker compose up -d                                 # Neo4j with Graph Data Science
grvr doctor                                          # checks keys, models and the database (no paid calls)
grvr eval --config configs/dev.yaml                  # tiny built-in corpus, a few cents at most
```

No key yet? `grvr eval --config configs/smoke.yaml` runs the whole flow with a fake model and no database.

## Planned output

* `results/` with the full table and charts (quality vs cost, recall by question type).
* A short write-up: where each pipeline wins, where it loses, and what it costs to get there.

## Roadmap

1. Corpus, question sets and the eval harness (metrics first, so every pipeline is judged the same way).
2. Pipelines 1 and 2 (the baselines to beat).
3. Graph extraction into Neo4j, entity resolution, pipeline 3.
4. Communities and summaries, pipeline 4; then the hybrid, pipeline 5.
5. Full run, report, charts, Obsidian export, write-up.
