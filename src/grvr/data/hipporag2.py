"""The HippoRAG 2 benchmark release (huggingface.co/datasets/osunlp/HippoRAG_2) turned into one dev set.

Each question in these files carries its own paragraphs: the gold ones plus distractors. The dev set samples
questions from three benchmarks and pools their paragraphs into one shared corpus, so every pipeline searches
the same few thousand passages and has to find the right ones among realistic distractors.

  MuSiQue          multi-hop, 2-4 hops, ~20 paragraphs per question, gold marked with is_supporting
  2WikiMultiHopQA  multi-hop, 4 question types, 10 paragraphs per question, gold named in supporting_facts
  PopQA            single-hop lookups (the control group), 2 paragraphs, gold = the subject's own article
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import httpx

from grvr.types import Corpus, Dataset, Passage, Question, QuestionType

BASE_URL = "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/main"
FILES = ["musique.json", "2wikimultihopqa.json", "popqa.json"]


def download(data_dir: Path) -> list[Path]:
    """Fetch the question files once (about 22 MB); existing files are kept."""
    folder = data_dir / "hipporag2"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FILES:
        path = folder / name
        if not path.exists():
            with httpx.stream("GET", f"{BASE_URL}/{name}", follow_redirects=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in resp.iter_bytes():
                        f.write(chunk)
        paths.append(path)
    return paths


def passage_id(title: str, text: str) -> str:
    """Stable id from the content, so the same paragraph from two questions becomes one passage."""
    return hashlib.sha1(f"{title}\x00{text}".encode()).hexdigest()[:16]


class _Pool:
    """Collects passages from many questions, de-duplicated by content."""

    def __init__(self) -> None:
        self.passages: dict[str, Passage] = {}

    def add(self, title: str, text: str) -> str:
        pid = passage_id(title, text)
        self.passages.setdefault(pid, Passage(id=pid, title=title, text=text))
        return pid


def _stratified(items: list[dict], key, n: int, rng: random.Random) -> list[dict]:
    """Sample n items keeping each group's share (hops, question type), so small groups are not lost."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    picked: list[dict] = []
    for name in sorted(groups):
        share = max(1, round(n * len(groups[name]) / len(items)))
        picked += rng.sample(groups[name], min(share, len(groups[name])))
    rng.shuffle(picked)
    return picked[:n]


def _musique(raw: list[dict], n: int, rng: random.Random, pool: _Pool) -> list[Question]:
    out = []
    for q in _stratified(raw, lambda q: q["id"].split("__")[0], n, rng):
        gold = []
        for p in q["paragraphs"]:
            pid = pool.add(p["title"], p["paragraph_text"])
            if p["is_supporting"]:
                gold.append(pid)
        out.append(
            Question(
                id=f"musique:{q['id']}",
                text=q["question"],
                qtype=QuestionType.MULTI_HOP,
                answers=[q["answer"], *q.get("answer_aliases", [])],
                gold_passage_ids=gold,
                source="musique",
                meta={"hops": int(q["id"][0])},
            )
        )
    return out


def _twowiki(raw: list[dict], n: int, rng: random.Random, pool: _Pool) -> list[Question]:
    out = []
    for q in _stratified(raw, lambda q: q["type"], n, rng):
        support = {title for title, _ in q["supporting_facts"]}
        gold = []
        for title, sentences in q["context"]:
            pid = pool.add(title, " ".join(s.strip() for s in sentences))
            if title in support:
                gold.append(pid)
        out.append(
            Question(
                id=f"2wiki:{q['_id']}",
                text=q["question"],
                qtype=QuestionType.MULTI_HOP,
                answers=[q["answer"]],
                gold_passage_ids=gold,
                source="2wikimultihopqa",
                meta={"type": q["type"]},
            )
        )
    return out


def _answer_in_gold_text(q: dict) -> bool:
    """PopQA was built to test what a model memorised: many subject articles never state the answer
    (for example a birthplace). Only questions answerable from their own passage test retrieval."""
    answers = [a.lower() for a in json.loads(q["possible_answers"])]
    gold_text = " ".join(p["text"].lower() for p in q["paragraphs"] if p["title"] == q["s_wiki_title"])
    return any(a in gold_text for a in answers)


def _popqa(raw: list[dict], n: int, rng: random.Random, pool: _Pool) -> list[Question]:
    out = []
    answerable = [q for q in raw if _answer_in_gold_text(q)]
    for q in rng.sample(answerable, n):
        gold = []
        for p in q["paragraphs"]:
            pid = pool.add(p["title"], p["text"])
            if p["title"] == q["s_wiki_title"]:
                gold.append(pid)
        out.append(
            Question(
                id=f"popqa:{q['id']}",
                text=q["question"],
                qtype=QuestionType.LOOKUP,
                answers=json.loads(q["possible_answers"]),
                gold_passage_ids=gold,
                source="popqa",
                meta={"property": q["prop"]},
            )
        )
    return out


def build_dev_set(data_dir: Path, per_dataset: int, seed: int) -> Dataset:
    """Sample per_dataset questions from each benchmark and pool their paragraphs into one corpus.

    The result is written to data/dev-<n>-<seed>.json, so every later run reads exactly the same set.
    """
    cached = data_dir / f"dev-{per_dataset}-{seed}.json"
    if cached.exists():
        return Dataset.model_validate_json(cached.read_text(encoding="utf-8"))

    download(data_dir)
    folder = data_dir / "hipporag2"
    rng = random.Random(seed)
    pool = _Pool()
    questions: list[Question] = []
    for name, builder in [("musique", _musique), ("2wikimultihopqa", _twowiki), ("popqa", _popqa)]:
        raw = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        questions += builder(raw, per_dataset, rng, pool)

    dataset = Dataset(
        corpus=Corpus(name=f"dev{per_dataset}", passages=list(pool.passages.values())), questions=questions
    )
    cached.write_text(dataset.model_dump_json(), encoding="utf-8")
    return dataset
