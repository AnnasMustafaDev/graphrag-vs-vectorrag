"""Oracle: hands the answer model the gold passages. Not a real retriever; it measures the ceiling."""

from __future__ import annotations

from grvr.pipelines.base import Pipeline, register
from grvr.types import Dataset, Question, Retrieved


@register
class Oracle(Pipeline):
    name = "oracle"

    def index(self, dataset: Dataset) -> None:
        self._passages = dataset.corpus.by_id()

    def retrieve(self, question: Question) -> Retrieved:
        gold = [self._passages[pid] for pid in question.gold_passage_ids if pid in self._passages]
        return self.fit_budget(gold)
