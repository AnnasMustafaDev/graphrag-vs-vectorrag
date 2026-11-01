from grvr.eval.metrics import bootstrap_ci, exact_match, normalize, recall_at_k, token_f1


def test_normalize_drops_case_punctuation_and_articles():
    assert normalize("The Saline Coast!") == "saline coast"


def test_exact_match_accepts_any_gold_answer():
    assert exact_match("the saline coast", ["Saline Coast"]) == 1.0
    assert exact_match("Saline", ["Saline Coast"]) == 0.0


def test_token_f1_gives_partial_credit():
    assert token_f1("Saline", ["Saline Coast"]) == 2 * 1.0 * 0.5 / 1.5
    assert token_f1("Dalby", ["Kestrel"]) == 0.0


def test_recall_at_k_counts_gold_in_top_k_only():
    assert recall_at_k(["p1", "p9", "p2"], ["p1", "p2"], k=2) == 0.5
    assert recall_at_k(["p1", "p9", "p2"], ["p1", "p2"], k=3) == 1.0
    assert recall_at_k(["p1"], [], k=2) is None


def test_bootstrap_interval_contains_the_mean():
    low, high = bootstrap_ci([0.0, 1.0] * 50)
    assert low <= 0.5 <= high
