"""The slot head's edit extraction (no model needed).

uv run --no-sync python -m nitpicky_model.test_ap_head
"""
from nitpicky_model.ap_head import edits, span_edit
from nitpicky_model.edits import apply_edits


def words_of(text):
    import re
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


def fix(text, e):
    return " ".join(apply_edits(text, [e]).split())


def main():
    t = "I discussed about it."
    w = words_of(t)
    assert fix(t, span_edit(t, w, "slot", 2, "")) == "I discussed it."  # delete
    t2 = "What kind of clothes I need?"
    assert fix(t2, span_edit(t2, words_of(t2), "gap", 4, "do")) == "What kind of clothes do I need?"  # insert
    t3 = "The cat sat in the mat."
    w3 = words_of(t3)
    assert fix(t3, span_edit(t3, w3, "slot", 0, "a")) == "A cat sat in the mat."  # case kept
    assert fix(t3, span_edit(t3, w3, "slot", 3, "on")) == "The cat sat on the mat."
    t4 = "and had a lot of fun"
    assert fix(t4, span_edit(t4, words_of(t4), "gap", 1, "i")) == "and I had a lot of fun"  # "I" capital
    # an insertion or deletion claims both neighbours, so merge's overlap check sees a model edit on the word before the gap
    # ("consideration" -> "consideration the" + the head's "the" gave "the the")
    t5 = "we should take into consideration environment."
    e5 = span_edit(t5, words_of(t5), "gap", 5, "the")
    assert e5 == {"start": 20, "end": 45, "replacement": "consideration the environment"}, e5
    assert span_edit(t, w, "slot", 2, "") == {"start": 2, "end": 17, "replacement": "discussed"}
    assert span_edit(t3, w3, "gap", 0, "the") is None  # never at a sentence's first word
    assert span_edit(t3, w3, "slot", 0, "") is None
    assert span_edit(t3, w3, "gap", 6, "the") is None  # never before punctuation
    assert span_edit(t3, w3, "gap", 4, "the") is None  # never a copy of a neighbour ("the the")
    cands = [{**span_edit(t2, words_of(t2), "gap", 4, "do"), "kind": "gap", "word": "do", "p": 0.9},
             {**span_edit(t2, words_of(t2), "gap", 2, "the"), "kind": "gap", "word": "the", "p": 0.6}]
    th = {"gap:do": 0.8, "gap:the": 0.7}
    assert edits(cands, th, "FW") == [{"start": 13, "end": 22, "replacement": "clothes do I"}]
    assert edits(cands, th, "AP") == []  # "do" is not an AP class; "the" is under its threshold
    assert edits(cands, {**th, "gap:the": 0.5}, "AP") == [{"start": 5, "end": 12, "replacement": "kind the of"}]
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
