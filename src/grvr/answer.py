"""The single answer step shared by every pipeline: same prompt, same model, same output rules."""

from __future__ import annotations

from grvr.llm import LLM, LLMResult
from grvr.types import Question, QuestionType, Retrieved

SYSTEM = (
    "You answer questions using only the provided context. "
    "If the context does not contain the answer, reply exactly: unknown."
)

SHORT_RULE = "Reply with the answer only: a few words, no explanation, no full sentence."
LONG_RULE = "Write a thorough answer in a few paragraphs, drawing on all relevant parts of the context."


def build_prompt(question: Question, retrieved: Retrieved) -> str:
    parts = []
    if retrieved.facts:
        parts.append("Facts:\n" + "\n".join(f"- {f}" for f in retrieved.facts))
    if retrieved.passages:
        parts.append(
            "Passages:\n"
            + "\n\n".join(f"[{i}] {p.title}\n{p.text}" for i, p in enumerate(retrieved.passages, start=1))
        )
    context = "\n\n".join(parts) or "(no context)"
    rule = LONG_RULE if question.qtype == QuestionType.GLOBAL else SHORT_RULE
    return f"Context:\n{context}\n\nQuestion: {question.text}\n\n{rule}"


def answer(llm: LLM, question: Question, retrieved: Retrieved) -> LLMResult:
    return llm.complete(SYSTEM, build_prompt(question, retrieved))
