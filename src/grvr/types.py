"""The data that flows between stages. Every pipeline reads a Corpus and Questions and returns Retrieved."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class QuestionType(StrEnum):
    MULTI_HOP = "multi_hop"
    GLOBAL = "global"  # broad, corpus-wide "what are the main themes" questions
    LOOKUP = "lookup"  # single-hop control questions


class Passage(BaseModel):
    id: str
    title: str = ""
    text: str


class Question(BaseModel):
    id: str
    text: str
    qtype: QuestionType
    answers: list[str] = Field(default_factory=list)  # accepted gold answers; empty for global questions
    gold_passage_ids: list[str] = Field(default_factory=list)
    source: str = ""  # dataset it came from, e.g. "musique"; results are also broken down by source
    meta: dict = Field(default_factory=dict)  # e.g. hops or the dataset's own question type


class Corpus(BaseModel):
    name: str
    passages: list[Passage]

    def by_id(self) -> dict[str, Passage]:
        return {p.id: p for p in self.passages}


class Dataset(BaseModel):
    corpus: Corpus
    questions: list[Question]


class Retrieved(BaseModel):
    """What a pipeline hands to the shared answer step."""

    passages: list[Passage] = Field(default_factory=list)  # ranked, best first
    facts: list[str] = Field(default_factory=list)  # graph facts or community summaries, as plain lines
    debug: dict = Field(default_factory=dict)  # pipeline-specific details kept in the run log


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        self.calls += other.calls


class Answer(BaseModel):
    question_id: str
    pipeline: str
    text: str
    retrieved_ids: list[str]
    latency_s: float
    usage: Usage
