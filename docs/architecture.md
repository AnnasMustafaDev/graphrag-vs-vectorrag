# Architecture

The project has one rule: **only retrieval changes between pipelines.** Data, embeddings, the answer prompt, the answer model, the context budget and the scoring are shared, so a difference in the results comes from how each pipeline retrieves.

## Components

```mermaid
flowchart LR
  subgraph Data
    L[Loaders<br/>fixture, HippoRAG 2, GraphRAG-Bench] --> D[(Dataset<br/>Corpus + Questions)]
  end
  subgraph Services["Shared services (pipelines/base.py)"]
    LLM[LLM<br/>GPT-4o mini<br/>disk cache + cost]
    EMB[Embedder<br/>text-embedding-3-small<br/>disk cache + cost]
    NEO[(Neo4j<br/>vectors + graph + GDS)]
  end
  subgraph Pipelines
    P0[oracle]
    P1[naive vector]
    P2[strong vector]
    P3[graph local]
    P4[graph global]
    P5[PPR hybrid]
  end
  D --> Pipelines
  Pipelines <--> Services
  Pipelines -->|Retrieved: passages + facts| A[Shared answer step<br/>answer.py]
  A --> E[Scoring<br/>eval/metrics.py]
  E --> R[results/run/<br/>rows + summary + config]
```

| Module | Responsibility |
| --- | --- |
| `types.py` | The data passed between stages: `Passage`, `Question`, `Dataset`, `Retrieved`, `Answer`, `Usage` |
| `config.py` | One YAML per run; the full config is saved with the results |
| `data/` | Loaders that turn each source into the same `Dataset` |
| `llm/` | One `complete(system, prompt, schema)` interface over OpenAI (and optionally Anthropic); SQLite cache; token and dollar accounting |
| `embed.py` | Batched, cached, unit-normalised embeddings with their own cost tracking |
| `store.py` | Neo4j driver, schema (constraints, vector index), helpers |
| `pipelines/` | `Pipeline` base class (`index`, `retrieve`, shared context budget) and a registry |
| `answer.py` | The single answer prompt: short answers for factual questions, paragraphs for broad ones |
| `eval/metrics.py` | Exact match, token F1, recall@k, bootstrap confidence intervals |
| `runner.py` | Runs pipelines, times every question, records usage, writes results |
| `cli.py` | `doctor`, `pipelines`, `eval`, `report`, `ask` |

## Graph model in Neo4j

```mermaid
flowchart LR
  P[":Passage<br/>id, title, text"] -->|MENTIONS| E1[":Entity<br/>name, type, description"]
  C[":Chunk<br/>text, embedding"] -->|PART_OF| P
  E1 -->|"REL {type, evidence}"| E2[":Entity"]
  E1 -->|IN_COMMUNITY| CM[":Community<br/>level, summary"]
```

Vector pipelines use `:Chunk` and the `chunk_embedding` vector index. Graph pipelines use `:Entity`, `:REL` and `:Community`. Everything carries a `corpus` property, so several datasets can live in one database.

## Indexing flow

```mermaid
flowchart TD
  C[Corpus passages] --> CH{Chunker}
  CH -->|fixed 512 tokens| V1[Chunks]
  CH -->|semantic split| V2[Chunks]
  V1 & V2 --> EM[Embed] --> VI[(Neo4j vector index)]
  V2 --> BM[BM25 index]
  C --> X[LLM extraction<br/>entities + relations, strict JSON]
  X --> ER[Entity resolution<br/>name + embedding + LLM check]
  ER --> G[(Neo4j graph)]
  G --> LD[Leiden communities<br/>Graph Data Science]
  LD --> CS[LLM community summaries] --> G
```

## Query flow

```mermaid
flowchart TD
  Q[Question] --> R{Pipeline}
  R -->|P1| N[Dense top-k]
  R -->|P2| H[BM25 + dense, RRF fusion, rerank]
  R -->|P3| LS[Match entities, expand 1-2 hops,<br/>rank linked passages + relation facts]
  R -->|P4| GS[Score community summaries,<br/>map-reduce answer]
  R -->|P5| PPR[Seeds from entities + vector hits,<br/>personalised PageRank, rank passages]
  N & H & LS & GS & PPR --> B[Fit the shared context budget]
  B --> A[Shared answer prompt, same model]
  A --> S[Score: EM, F1, recall@k, judge, latency, cost]
```

## Evaluation flow

```mermaid
sequenceDiagram
  participant CLI as grvr eval
  participant Run as runner
  participant P as pipeline
  participant LLM
  CLI->>Run: config + dataset
  Run->>P: index(dataset) (timed, usage recorded)
  loop every question
    Run->>P: retrieve(question)
    P-->>Run: Retrieved (passages, facts)
    Run->>LLM: shared answer prompt
    LLM-->>Run: answer + tokens
    Run->>Run: metrics + latency + cost, append row
  end
  Run->>CLI: summary per question type, with confidence intervals
```

## Reproducibility

* Every LLM and embedding call is cached by its exact inputs, so a rerun costs nothing and gives the same answers.
* Cached results keep their original token usage, so cost figures are stable across reruns.
* `summary.json` stores the full config, git commit, package version and Python version.
* `temperature=0` and a fixed `seed` for every OpenAI call; seeded question sampling.
* Latency numbers come from a run with an empty cache.
