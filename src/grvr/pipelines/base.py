"""The contract every retrieval pipeline follows, and the shared services it can use.

A pipeline only decides *what to retrieve*. Indexing writes into Neo4j; retrieval returns passages and
facts within the same context budget; the answer step (answer.py) is identical for every pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property

from grvr.config import RunConfig
from grvr.embed import Embedder
from grvr.llm import LLM, make_llm
from grvr.store import Store
from grvr.types import Dataset, Passage, Question, Retrieved, Usage

CHARS_PER_TOKEN = 4  # rough, model-independent estimate used only for the shared context budget


class Services:
    """Shared, lazily created services, so a pipeline that needs no database never connects to one."""

    def __init__(self, cfg: RunConfig):
        self.cfg = cfg

    @cached_property
    def llm(self) -> LLM:
        return make_llm(self.cfg.llm, self.cfg.cache_dir)

    @cached_property
    def judge(self) -> LLM:
        """A separate LLM object, so grading never counts towards a pipeline's own cost."""
        return make_llm(self.cfg.judge_llm, self.cfg.cache_dir)

    @cached_property
    def embedder(self) -> Embedder:
        return Embedder(self.cfg.embed, self.cfg.cache_dir)

    def spend(self) -> Usage:
        """Everything the pipelines have spent so far: LLM calls plus embedding calls."""
        total = self.llm.total.model_copy()
        if "embedder" in self.__dict__:
            total.add(self.embedder.total)
        return total

    @cached_property
    def store(self) -> Store:
        return Store(self.cfg.neo4j)

    def close(self) -> None:
        if "store" in self.__dict__:
            self.store.close()


class Pipeline(ABC):
    name: str = "base"

    def __init__(self, services: Services):
        self.s = services
        self.cfg = services.cfg

    def index(self, dataset: Dataset) -> None:  # noqa: B027 - optional for pipelines without an index
        """Build whatever this pipeline retrieves from. Must be safe to rerun."""

    @abstractmethod
    def retrieve(self, question: Question) -> Retrieved: ...

    def fit_budget(self, passages: list[Passage], facts: list[str] | None = None) -> Retrieved:
        """Keep facts and passages, in rank order, until the shared token budget is used up."""
        budget = self.cfg.retrieval.context_token_budget * CHARS_PER_TOKEN
        kept_facts, kept_passages = [], []
        for fact in facts or []:
            if len(fact) > budget:
                break
            kept_facts.append(fact)
            budget -= len(fact)
        for p in passages:
            size = len(p.title) + len(p.text)
            if size > budget:
                break
            kept_passages.append(p)
            budget -= size
        return Retrieved(passages=kept_passages, facts=kept_facts)


_REGISTRY: dict[str, type[Pipeline]] = {}


def register(cls: type[Pipeline]) -> type[Pipeline]:
    _REGISTRY[cls.name] = cls
    return cls


def get_pipeline(name: str, services: Services) -> Pipeline:
    import grvr.pipelines  # noqa: F401 - importing the package registers every pipeline

    if name not in _REGISTRY:
        raise ValueError(f"Unknown pipeline {name!r}. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](services)


def available() -> list[str]:
    import grvr.pipelines  # noqa: F401

    return sorted(_REGISTRY)
