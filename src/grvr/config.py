"""Run configuration: one YAML file per experiment, so every result can be traced to its settings."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: str = "openai"  # "openai", "anthropic" or "fake" (tests)
    model: str = "gpt-4o-mini"
    max_tokens: int = 2048
    timeout_s: float = 120.0


class EmbedConfig(BaseModel):
    model: str = "text-embedding-3-small"
    batch_size: int = 128


class Neo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    database: str = "neo4j"

    @property
    def password(self) -> str:
        return os.environ.get("NEO4J_PASSWORD", "")


class DataConfig(BaseModel):
    source: str = "fixture"  # "fixture" or "dev" (MuSiQue + 2WikiMultiHopQA + PopQA sample)
    per_dataset: int = 100  # questions sampled from each benchmark for the dev set
    max_questions: int | None = None
    seed: int = 13
    data_dir: Path = Path("data")


class RetrievalConfig(BaseModel):
    top_k: int = 5
    context_token_budget: int = 4000  # the same budget for every pipeline keeps the comparison fair


class RunConfig(BaseModel):
    name: str = "dev"
    llm: LLMConfig = Field(default_factory=LLMConfig)  # extraction, summaries and answers
    judge: LLMConfig | None = None  # defaults to llm when unset
    embed: EmbedConfig = Field(default_factory=EmbedConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    pipelines: list[str] = Field(default_factory=lambda: ["oracle"])
    cache_dir: Path = Path(".cache")
    results_dir: Path = Path("results")

    @property
    def judge_llm(self) -> LLMConfig:
        return self.judge or self.llm


def load_config(path: str | Path) -> RunConfig:
    with open(path, encoding="utf-8") as f:
        return RunConfig.model_validate(yaml.safe_load(f) or {})
