"""A tiny invented corpus for tests and smoke runs. Two-hop questions need facts from two passages."""

from __future__ import annotations

from grvr.types import Corpus, Dataset, Passage, Question, QuestionType

PASSAGES = [
    (
        "p1",
        "Lumen Labs",
        "Lumen Labs is a robotics company founded in 2011 by Mara Venn in the city of Kestrel.",
    ),
    ("p2", "Mara Venn", "Mara Venn studied physics at Orrin University before founding a robotics company."),
    (
        "p3",
        "Kestrel",
        "Kestrel is a port city on the Saline Coast. Its largest employer is the Kestrel shipyard.",
    ),
    (
        "p4",
        "Orrin University",
        "Orrin University is located in Dalby and is known for its physics department.",
    ),
    ("p5", "Tide-7", "Tide-7 is an underwater drone built by Lumen Labs for inspecting ship hulls."),
    ("p6", "Kestrel shipyard", "The Kestrel shipyard was the first customer of the Tide-7 drone."),
    ("p7", "Dalby", "Dalby is an inland town famous for its spring flower market."),
    ("p8", "Saline Coast", "The Saline Coast stretches for 300 km and has three major ports."),
]

QUESTIONS = [
    (
        "q1",
        "In which town did the founder of Lumen Labs study?",
        ["Dalby"],
        ["p1", "p2", "p4"],
        QuestionType.MULTI_HOP,
    ),
    (
        "q2",
        "Which company built the drone whose first customer was the Kestrel shipyard?",
        ["Lumen Labs"],
        ["p6", "p5"],
        QuestionType.MULTI_HOP,
    ),
    (
        "q3",
        "On which coast is the city where Lumen Labs was founded?",
        ["Saline Coast", "the Saline Coast"],
        ["p1", "p3"],
        QuestionType.MULTI_HOP,
    ),
    (
        "q4",
        "What is Dalby famous for?",
        ["its spring flower market", "spring flower market"],
        ["p7"],
        QuestionType.LOOKUP,
    ),
    ("q5", "What are the main themes of this collection?", [], [], QuestionType.GLOBAL),
]


def fixture_dataset() -> Dataset:
    corpus = Corpus(name="fixture", passages=[Passage(id=i, title=t, text=x) for i, t, x in PASSAGES])
    questions = [
        Question(id=i, text=t, answers=a, gold_passage_ids=g, qtype=q, source="fixture")
        for i, t, a, g, q in QUESTIONS
    ]
    return Dataset(corpus=corpus, questions=questions)
