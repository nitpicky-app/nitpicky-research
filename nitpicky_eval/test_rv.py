"""The decision rule's statistics, MBR, the banlist's backtrack point, the contrast set's perturbations, the drift rule.

uv run --no-sync python -m nitpicky_eval.test_rv     (no models loaded)
"""
import random

from nitpicky_eval import rv
from nitpicky_eval.rv_meaning import operating_point, perturb
from nitpicky_eval.rv_register import auc, counts, drifted

SRC = "The meeting starts in the evening, so we can drive there after work."


def test_mcnemar_exact():
    assert rv.mcnemar_p(0, 0) == 1.0
    assert abs(rv.mcnemar_p(10, 0) - 2 / 2 ** 10) < 1e-12  # all ten discordant pairs one way
    assert abs(rv.mcnemar_p(5, 5) - 1.0) < 1e-12
    assert rv.mcnemar_p(20, 8) < 0.05 < rv.mcnemar_p(15, 8)


def test_paired_delta():
    a, b = [1] * 60 + [0] * 40, [1] * 50 + [0] * 50
    d, low, high = rv.paired_delta(a, b)
    assert abs(d - 0.10) < 1e-12 and 0 < low <= d <= high


def test_decide_needs_all_three():
    per = lambda flags, slice_="needs_work": [{"id": str(k), "usable": f, "meaning_fail": False, "drift": False, "ai_tone": False,
                                               "over_edit": False, "unchanged": False, "changed": 0.3, "style_fail": False,
                                               "grammar_added": False, "slice": slice_, "source": "x", "s": 1.0, "words": 50}
                                              for k, f in enumerate(flags)]
    old = per([True] * 50 + [False] * 450)
    new = per([True] * 50 + [True] * 30 + [False] * 420)  # +6 points, 30 discordant, all one way
    v = rv.decide(new, old)
    assert v["pass"] and v["b_new_only"] == 30 and v["c_old_only"] == 0
    worse_meaning = [dict(p, meaning_fail=k < 20) for k, p in enumerate(new)]
    assert not rv.decide(worse_meaning, old)["pass"]  # +4 points of meaning failures breaks the guard
    small = per([True] * 50 + [True] * 10 + [False] * 440)  # +2 points: under +3
    assert not rv.decide(small, old)["pass"]
    assert rv.decide(per([True] * 50 + [False] * 450), old, noninferior=True)["pass"]  # equal: non-inferior


def test_chrf():
    assert rv.chrf("abc def", "abc def") == 1.0
    assert rv.chrf("abc", "xyz") == 0.0
    assert rv.chrf("the cat sat", "the cat sat down") > rv.chrf("a dog ran", "the cat sat down")


def test_mbr_pick():
    good1 = "The meeting begins in the evening, so we can drive over after work."
    good2 = "The meeting begins in the evening, so we can drive there once work ends."
    odd = "Our gathering kicks off at dusk, meaning a drive after work is doable."
    assert rv.mbr_pick(SRC, [SRC, good1, good2, odd]) in (good1, good2)  # the copy fails passes; consensus beats the outlier
    src2, sure = "Ana thinks it might rain on ten of the days.", ["Ana thinks it will rain on ten of the days.", "Ana thinks it will rain for ten of the days."]
    kept = "Ana believes it might rain on 10 of those days."
    assert rv.slip_flags(src2, sure[0]) == ["certainty"] and not rv.slip_flags(src2, kept)  # ten = 10
    assert rv.mbr_pick(src2, [*sure, kept]) in (kept, *sure) and rv.mbr_pick(SRC, [SRC, SRC]) == SRC  # none passes: the first (greedy) try


def test_first_violation():
    assert rv.first_violation(SRC, "The meeting begins in the evening, so we can drive over after work.") is None
    out = "The meeting begins in the evening; we can drive over after work."
    start, end = rv.first_violation(SRC, out)
    assert out[start:end] == ";"
    out = "The meeting begins in the evening, so we can seamlessly drive over after work."
    start, end = rv.first_violation(SRC, out)
    assert out[start:end].lower() == "seamlessly", out[start:end]
    out = "The meeting, which plays a key role, begins in the evening, so we drive after work."
    start, end = rv.first_violation(SRC, out)
    assert out[start:end] == "plays a key role", out[start:end]


def test_perturbations_change_meaning_words():
    rng = random.Random(0)
    assert perturb("negation", "She was at home.", rng) == "She was not at home."
    assert perturb("time", "We left in the morning.", rng) == "We left in the evening."
    assert perturb("number", "He has 3 cats.", rng) != "He has 3 cats."
    assert perturb("agent", "Yesterday Smith beat Jones in the final.", rng) == "Yesterday Jones beat Smith in the final."
    assert perturb("agent", "Then he left.", rng) == "Then she left."  # no two names: a pronoun swap
    assert perturb("tense", "It is cold.", rng) == "It was cold."


def test_tense_shift():
    assert rv.tense_shift("He was here and she had left.", "He is here and she has left.")
    assert not rv.tense_shift("He was here.", "He was there.")
    assert not rv.tense_shift("They is late.", "They are late.")  # an agreement fix, not a tense change


def test_operating_point():
    t = operating_point(list(range(100)))  # flag when score < t: at most 5 of 100 below
    assert t == 5


def test_drift_rule():
    calm = {"formality_delta": 0.1, "adds_p1": False, "adds_p2": False, "contr_delta": 0}
    assert drifted(calm, 0.5) is False
    assert drifted({**calm, "formality_delta": -0.6}, 0.5)
    assert drifted({**calm, "adds_p2": True}, 0.5)  # "someone that you care about"
    assert drifted({**calm, "contr_delta": 2}, 0.5)
    assert counts("You don't know what I'm saying.") == {"p1": 1, "p2": 1, "contr": 2, "nominal": 0, "particip": 0}
    assert auc([0, 1], [2, 3]) == 1.0 and auc([1], [1]) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_rv: ALL CHECKS PASSED")
