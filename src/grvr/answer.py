"""The single answer step shared by every pipeline: same prompt, same model, same output rules.

Factual questions get a short reasoning step before the final answer. Multi-hop questions need the model to
chain facts across passages; without room to reason it often gives up with "unknown" even when every fact is
in the context. Every pipeline goes through this same step, so it raises the ceiling for all of them equally.
"""

from __future__ import annotations

from grvr.llm import LLM
from grvr.types import Question, QuestionType, Retrieved

SYSTEM = (
    "You answer questions using only the provided context. The answer may need facts from several passages: "
    "connect them step by step. If the context really does not contain the answer, the answer is: unknown."
)

SHORT_RULE = (
    "First reason briefly, connecting the relevant facts. Then give the final answer: only the answer itself, "
    "a few words, no full sentence."
)
LONG_RULE = "Write a thorough answer in a few paragraphs, drawing on all relevant parts of the context."

SHORT_SCHEMA = {
    "title": "answer",
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}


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


def answer(llm: LLM, question: Question, retrieved: Retrieved) -> str:
    """The final answer text. Reasoning is requested but only the answer is scored."""
    prompt = build_prompt(question, retrieved)
    if question.qtype == QuestionType.GLOBAL:
        return llm.complete(SYSTEM, prompt).text.strip()
    return str(llm.complete(SYSTEM, prompt, schema=SHORT_SCHEMA).parsed().get("answer", "")).strip()
