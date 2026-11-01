from grvr.chunking import fixed_chunks, split_sentences
from grvr.llm.base import LLM
from grvr.llm.fake import FakeProvider
from grvr.pipelines.vector import passages_in_order, rrf
from grvr.rerank import rerank
from grvr.types import Passage


def test_fixed_chunks_overlap_and_stay_inside_their_passage():
    p = Passage(id="p", title="T", text=" ".join(f"w{i}" for i in range(250)))
    chunks = fixed_chunks([p], words=128, overlap=32)
    assert [c.id for c in chunks] == ["p:f0", "p:f1", "p:f2"]
    assert all(c.passage_id == "p" for c in chunks)
    assert chunks[0].text.split()[-32:] == chunks[1].text.split()[:32]


def test_short_passage_is_one_chunk():
    assert len(fixed_chunks([Passage(id="p", title="T", text="short text")])) == 1


def test_sentence_split_keeps_abbreviation_like_initials_together_enough():
    assert split_sentences("He was born in 1900. He died in 1950.") == [
        "He was born in 1900.",
        "He died in 1950.",
    ]


def test_rrf_rewards_items_ranked_well_in_both_lists():
    assert rrf([["a", "b", "c"], ["b", "c", "a"]])[0] == "b"


def test_passages_in_order_deduplicates_and_keeps_first_rank():
    ps = {i: Passage(id=i, text=i) for i in "abc"}
    assert [p.id for p in passages_in_order(["b", "a", "b", "c"], ps)] == ["b", "a", "c"]


def test_rerank_keeps_every_candidate_even_if_the_model_drops_some():
    order = rerank(LLM(FakeProvider()), "q", ["x", "y", "z"])
    assert sorted(order) == [0, 1, 2]
