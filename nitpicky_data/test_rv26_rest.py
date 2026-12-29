"""Self-check for RV26's least-change ReST ranking and verifier pick (no pytest in the test machine env): python -m nitpicky_data.test_rv26_rest"""
from nitpicky_data.rv26_rest import candidates, pick
from training.job_rv26_verify import rank

SRC = "The old man walked slowly to the small shop near the river every morning before work."
A = "The old man walked slowly to the little shop by the river every morning before work."  # 2 of 16 words
B = "The old man strolled slowly to the small shop near the river each morning before work."  # 2 of 16: ties with A
C = "The old man strolled slowly to the little shop by the river each morning before work."  # 4 of 16
OUTS = [SRC, A, B, C, A, ""]  # a copy (under the floor), a duplicate and an empty sample


def cand(out, change, meaning=0.9, style=0.9, grammar_added=0):
    return {"out": out, "change": change, "meaning": meaning, "style": style, "grammar_added": grammar_added}


def test():
    assert candidates(SRC, OUTS) == {A: 0.125, B: 0.125, C: 0.25}
    outs = lambda cs: [c["out"] for c in rank(cs)]
    # least change first; a tie goes to the higher style
    assert outs([cand(C, 0.25), cand(A, 0.125, style=0.85), cand(B, 0.125, style=0.95)]) == [B, A, C]
    # gate rv1: meaning < 0.5, style < 0.8 or added grammar errors drop a candidate
    assert outs([cand(A, 0.125, meaning=0.2), cand(B, 0.125, grammar_added=1), cand(C, 0.25)]) == [C]
    assert outs([cand(A, 0.125, style=0.5), cand(B, 0.125, style=0.81)]) == [B]
    assert outs([cand(A, 0.125, meaning=0), cand(C, 0.25, style=0.1)]) == []
    # the verifier: the first unflagged candidate in rank order; unreached or all flagged -> dropped
    ranked = {"x": [(B, 0.125, {}), (A, 0.125, {}), (C, 0.25, {})], "z": [(C, 0.25, {})], "w": [(A, 0.125, {})]}
    got = pick(ranked, {"x": [True, False], "z": [True], "w": []})
    assert got["x"][0] == A and "z" not in got and "w" not in got, got
    assert pick(ranked, {"x": [False]})["x"][0] == B and pick(ranked)["z"][0] == C
    print("ok")


if __name__ == "__main__":
    test()
