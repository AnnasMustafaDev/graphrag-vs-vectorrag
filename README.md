# GraphRAG vs vector RAG

**When does a knowledge graph actually beat vector search, and what does it cost?**

This project compares retrieval pipelines on the same corpus, the same 300 questions and the same answering model. Only the retrieval step changes, and every pipeline is scored the same way: answer quality, retrieval recall, latency and cost.

Most GraphRAG posts show one impressive answer. This one runs a fair comparison against a strong vector baseline, with confidence intervals, and ends with a decision guide: use a graph when …, skip it when ….

> **Status:** the evaluation harness and both vector baselines are done, with results below. Graph pipelines are being built next (see [Roadmap](#roadmap)).

## Results so far

300 questions from the [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) release, stratified by type: 100 MuSiQue (2 to 4 hops), 100 2WikiMultiHopQA (multi-hop) and 100 PopQA (single-fact lookups). The corpus pools their paragraphs into 2,687 passages. Answers come from GPT-4o mini and are scored by an LLM judge, with 95% bootstrap confidence intervals.

| Pipeline | Judge accuracy (95% CI) | Multi-hop | Lookups | Recall@5 | p50 latency | Cost per 1,000 questions |
| --- | --- | --- | --- | --- | --- | --- |
| **Oracle** (gold passages, the ceiling) | **0.80** (0.75 to 0.84) | 0.77 | 0.86 | 1.00 | 0.97 s | $0.10 |
| **Naive vector** | 0.63 (0.57 to 0.68) | 0.51 | 0.86 | 0.78 | 1.19 s | $0.16 |
| **Hybrid vector** (strong baseline) | 0.64 (0.58 to 0.69) | 0.54 | 0.84 | 0.81 | 1.67 s | $0.47 |

![Answer quality vs cost per pipeline, with 95% confidence intervals](docs/img/quality-vs-cost.png)

What this shows so far:

* **Lookups are solved.** Simple single-fact questions score the same as the oracle with plain vector search, so a graph has nothing to add there.
* **Multi-hop is the gap.** On MuSiQue the oracle reaches 0.65 but naive vector gets 0.36 and the hybrid 0.40. The missing passages are the second and third hop, which never look similar to the question. This is the gap a graph is meant to close.
* **A stronger vector pipeline barely helps.** BM25 plus dense search, fusion and LLM reranking add about one point overall at three times the query cost. The multi-hop problem is structural, not a ranking problem.

Indexing the 2,687 passages cost about $0.01 in embeddings for each vector pipeline. Total API spend for everything above is about $0.32.

## The pipelines

Every pipeline uses the same passages, the same embedding model (`text-embedding-3-small`) and the same answer step, so only retrieval changes.

| # | Pipeline | How it retrieves | Status |
| --- | --- | --- | --- |
| 0 | Oracle | The gold supporting passages: the upper bound for any retriever | Done |
| 1 | Naive vector | Fixed 128-word chunks with 32-word overlap, dense top-k from a Neo4j vector index | Done |
| 2 | Hybrid vector | Semantic chunking, BM25 plus dense search, reciprocal rank fusion, listwise LLM rerank of the top 30 | Done |
| 3 | GraphRAG local | The LLM extracts entities and relations into Neo4j, with entity resolution; retrieves an entity's neighbourhood plus its source passages | Next |
| 4 | GraphRAG global | Leiden communities over the graph, an LLM summary per community, for broad "main themes" questions | Planned |
| 5 | Graph hybrid | Vector hits seed the graph, then personalised PageRank expands to connected passages (HippoRAG-style) | Planned |

## How it's measured

| What | How |
| --- | --- |
| Answer quality | Exact match and token F1 on short answers, plus an LLM judge (strict JSON verdict). The judge is checked against hand labels (`grvr judge-check`) before it's trusted. |
| Retrieval | Recall@2, @5 and @10 of the gold supporting passages |
| Uncertainty | 95% bootstrap confidence intervals for every score |
| Speed | p50 and p95 latency per question |
| Cost | Tokens and dollars for indexing and per question, recorded for every call |

Fairness rules: one shared answer prompt (reasoning, then a short answer), one context budget for every pipeline (about 4,000 tokens), and pipelines return whole passages so recall is comparable. The answer model runs at temperature 0 with a fixed seed, and every call is cached on disk with its original usage, so reruns are free and report the same cost.

## Architecture

```mermaid
flowchart LR
    D[HippoRAG 2 data<br/>MuSiQue, 2Wiki, PopQA] --> S[Dev set<br/>300 questions, 2,687 passages]
    S --> P{Pipeline}
    P --> N[Naive vector]
    P --> H[Hybrid vector]
    P --> G[Graph pipelines]
    N & H & G --> DB[(Neo4j<br/>vector index + graph)]
    N & H & G --> A[Shared answer step<br/>GPT-4o mini]
    A --> E[Scoring<br/>EM, F1, judge, recall, CI]
    E --> R[results/ summary.json<br/>per question type and dataset]
```

More detail, including the data flow and the schema, is in [docs/architecture.md](docs/architecture.md).

## Stack

* **Neo4j 5** (Docker) for the vector indexes and the graph, with Graph Data Science for communities
* **OpenAI**: GPT-4o mini for answers, reranking and judging; `text-embedding-3-small` for embeddings. Anthropic models are also supported.
* **Python 3.12**, Pydantic, Typer CLI, rank-bm25, NumPy, pandas
* **Tests and CI**: pytest and ruff on GitHub Actions, plus an offline smoke run with a fake model

## Quick start

Needs Python 3.11+, Docker and an OpenAI API key.

```bash
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                                 # then set NEO4J_PASSWORD and OPENAI_API_KEY
docker compose up -d                                 # Neo4j with Graph Data Science
grvr doctor                                          # checks keys, models and the database (no paid calls)
grvr eval --config configs/fixture.yaml              # tiny built-in corpus, costs a fraction of a cent
grvr eval --config configs/dev.yaml                  # the 300-question run (about $0.30 the first time)
grvr report results/dev                              # the results table
```

No key yet? `grvr eval --config configs/smoke.yaml` runs the whole flow with a fake model and no database.

Other commands: `grvr ask "question" --pipeline hybrid` for a single question, `grvr pipelines` to list them, `grvr judge-check results/dev` to compare the judge with your own labels.

### Reproduce the results above

```bash
grvr eval --config configs/dev.yaml                  # oracle, naive and hybrid on the 300-question dev set (seed 13)
grvr report results/dev --markdown --chart docs/img/quality-vs-cost.png
```

`report --markdown` writes `results/dev/report.md` with the table in this README, and `--chart` draws the quality-vs-cost plot. The dev set is sampled with a fixed seed, the answer model runs at temperature 0 with a fixed seed, and every API call is cached, so a rerun gives the same numbers and costs nothing after the first run.

## Roadmap

1. ~~Dev set, scoring and the LLM judge~~ (done)
2. ~~Naive and hybrid vector baselines~~ (done)
3. Graph extraction into Neo4j with entity resolution, then GraphRAG local (pipeline 3)
4. Communities and summaries (pipeline 4), then the graph hybrid (pipeline 5)
5. Global questions, judged pairwise as in the Microsoft GraphRAG paper
6. Full report with charts, a decision guide, and an Obsidian export of the extracted graph

## Licence

MIT. The datasets keep their own licences (MuSiQue, 2WikiMultiHopQA and PopQA via the HippoRAG 2 release).
