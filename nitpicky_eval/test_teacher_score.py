from nitpicky_eval.teacher_score import union2, vote

SRC = "I ate a apple yesterday."


def test_vote_keeps_majority():
    samples = ["I ate an apple yesterday."] * 3 + [SRC]
    assert vote(samples, SRC, 3) == "I ate an apple yesterday."
    assert vote(samples, SRC, 4) == SRC


def test_union2_needs_both_families():
    assert union2(["I ate an apple yesterday."], ["I eat a apple yesterday."], SRC) == SRC
    assert union2(["I ate an apple yesterday.", SRC], ["I eat an apple yesterday."], SRC) == "I ate an apple yesterday."


def test_vote_keeps_untouched_when_no_agreement():
    samples = ["I ate an apple yesterday.", "I eat a apple yesterday.", "I ate a apple today.", "We ate a apple yesterday."]
    assert vote(samples, SRC, 2) == SRC
