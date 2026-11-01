"""LLM judge for short answers: is the prediction the same answer as any gold answer, even if worded differently?

Exact match misses "June of 1982" vs "June 1982"; the judge catches those. Because judges have biases,
`grvr judge-check` exports a sample for a human to label and reports how often the judge agrees.
"""

from __future__ import annotations

from grvr.llm import LLM
from grvr.types import Question

SYSTEM = (
    "You grade answers to factual questions. You are given the question, the accepted gold answers and a "
    "predicted answer. The prediction is correct when it refers to the same thing as any gold answer, even if "
    "worded differently, more or less specific in a harmless way (for example a full date that includes the gold "
    "year), or written with extra words. It is incorrect when it names something else, contradicts the gold "
    "answer, hedges between options, or says it does not know."
)

SCHEMA = {
    "title": "verdict",
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "One short sentence."},
        "correct": {"type": "boolean"},
    },
    "required": ["reason", "correct"],
    "additionalProperties": False,
}


def judge(llm: LLM, question: Question, prediction: str) -> tuple[float, str]:
    prompt = (
        f"Question: {question.text}\n"
        f"Gold answers: {' | '.join(question.answers)}\n"
        f"Predicted answer: {prediction}\n\n"
        "Reason in one sentence first, then decide."
    )
    verdict = llm.complete(SYSTEM, prompt, schema=SCHEMA).parsed()
    return float(bool(verdict.get("correct"))), str(verdict.get("reason", ""))
