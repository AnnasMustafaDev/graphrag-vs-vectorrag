"""Listwise reranking with the LLM: one call reads the question and the candidate chunks and returns them
in order of usefulness. Slower and costlier than the first search, but it reads the text closely."""

from __future__ import annotations

from grvr.llm import LLM

SYSTEM = (
    "You rank text snippets by how useful they are for answering a question. A snippet is useful if it "
    "states a fact needed for the answer, including facts needed for an intermediate step of a multi-step "
    "question. Return the snippet numbers, most useful first. Leave out snippets that do not help."
)

SCHEMA = {
    "title": "ranking",
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ranking"],
    "additionalProperties": False,
}


def rerank(llm: LLM, question: str, texts: list[str], max_words: int = 90) -> list[int]:
    """Indices into `texts`, best first. Candidates the model leaves out keep their original order at the end."""
    listing = "\n".join(f"[{i}] {' '.join(t.split()[:max_words])}" for i, t in enumerate(texts))
    prompt = f"Question: {question}\n\nSnippets:\n{listing}"
    ranked = llm.complete(SYSTEM, prompt, schema=SCHEMA).parsed().get("ranking", [])
    seen, order = set(), []
    for i in ranked:
        if isinstance(i, int) and 0 <= i < len(texts) and i not in seen:
            seen.add(i)
            order.append(i)
    return order + [i for i in range(len(texts)) if i not in seen]
