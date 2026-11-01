"""The dev-set builder on a tiny hand-made copy of the three benchmark formats (no download)."""

import json

from grvr.data.hipporag2 import build_dev_set, passage_id


def _write(folder, name, data):
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_dev_set_pools_paragraphs_and_marks_gold(tmp_path):
    folder = tmp_path / "hipporag2"
    folder.mkdir()
    _write(
        folder,
        "musique",
        [
            {
                "id": "2hop__1_2",
                "question": "Q1?",
                "answer": "A1",
                "answer_aliases": ["a one"],
                "answerable": True,
                "paragraphs": [
                    {"idx": 0, "title": "T1", "paragraph_text": "gold one", "is_supporting": True},
                    {"idx": 1, "title": "Shared", "paragraph_text": "shared text", "is_supporting": False},
                ],
            }
        ],
    )
    _write(
        folder,
        "2wikimultihopqa",
        [
            {
                "_id": "w1",
                "type": "compositional",
                "question": "Q2?",
                "answer": "A2",
                "context": [["T2", ["gold ", "two"]], ["Shared", ["shared text"]]],
                "supporting_facts": [["T2", 0]],
            }
        ],
    )
    _write(
        folder,
        "popqa",
        [
            {
                "id": 7,
                "question": "Q3?",
                "possible_answers": '["A3"]',
                "s_wiki_title": "T3",
                "prop": "occupation",
                "paragraphs": [
                    {"title": "T3", "text": "gold three says A3"},
                    {"title": "Other", "text": "noise"},
                ],
            }
        ],
    )

    ds = build_dev_set(tmp_path, per_dataset=1, seed=1)

    assert len(ds.questions) == 3
    assert len(ds.corpus.passages) == 5  # "Shared" appears twice but is stored once
    by_source = {q.source: q for q in ds.questions}
    assert by_source["musique"].answers == ["A1", "a one"]
    assert by_source["musique"].gold_passage_ids == [passage_id("T1", "gold one")]
    assert by_source["2wikimultihopqa"].gold_passage_ids == [passage_id("T2", "gold two")]
    assert by_source["popqa"].qtype == "lookup"
    assert (tmp_path / "dev-1-1.json").exists()  # cached, so later runs use the identical set


def test_popqa_keeps_only_questions_answerable_from_their_passage():
    from grvr.data.hipporag2 import _answer_in_gold_text

    q = {
        "possible_answers": '["Vienna"]',
        "s_wiki_title": "Joseph Urban",
        "paragraphs": [{"title": "Joseph Urban", "text": "An Austrian-American architect."}],
    }
    assert not _answer_in_gold_text(q)
    q["paragraphs"][0]["text"] = "Born in Vienna, he was an architect."
    assert _answer_in_gold_text(q)
