"""Self-check for nitpicky_eval.esc. uv run --no-sync python -m nitpicky_eval.test_esc"""
import numpy as np

from .esc import apply, choose_t, feats, fit, matrix, predict, select


def main():
    # apply: replacement, insertion, deletion, on source tokens
    assert apply("She go to school yesterday .", [(1, 2, "went"), (3, 3, "the"), (4, 5, "")]) == "She went to the school ."
    # select: greedy by probability; overlapping spans and same-start insertions conflict, touching spans don't
    cands = [(1, 2, "goes"), (1, 2, "went"), (1, 1, "has"), (2, 2, "to"), (0, 1, "He")]
    assert select(cands, [0.9, 0.95, 0.8, 0.7, 0.1], 0.5) == [(1, 2, "went"), (2, 2, "to")]
    assert select(cands, [0.9, 0.95, 0.8, 0.7, 0.1], 0.99) == []
    # features: member x type crossed, agreement count, length bucket
    f = feats("R:VERB", ["12B", "G22"], 1, 1)
    assert {"bias", "t=R:VERB", "m=12B", "m=G22", "m=12B|t=R:VERB", "m=G22|t=R:VERB", "n=2", "len=1"} == set(f)
    # logistic regression learns that 12B-proposed edits are right and G22-alone ones wrong
    rows = [feats("R:VERB", ["12B"], 1, 1)] * 40 + [feats("R:VERB", ["G22"], 1, 1)] * 40
    y = np.array([1] * 36 + [0] * 4 + [1] * 4 + [0] * 36, float)
    X, vocab = matrix(rows)
    w = fit(X, y, 1.0)
    p = predict(w, matrix(rows, vocab)[0])
    assert p[0] > 0.8 and p[-1] < 0.2, (p[0], p[-1])
    assert matrix([["never-seen"]], vocab)[0][0, vocab["bias"]] == 0  # unknown features are dropped
    # threshold: picks the cut that keeps the right edits only (one sentence, two candidates, one gold)
    t = choose_t([[(0, 1, "a"), (2, 3, "b")]], [[0.9, 0.3]], [[1, 0]], [1])
    assert 0.3 < t <= 0.9, t
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
