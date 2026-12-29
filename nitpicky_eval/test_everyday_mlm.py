"""uv run python -m nitpicky_eval.test_everyday_mlm  (or pytest; "Everyday mistakes: the masked-LM check"; no model needed)"""
import json
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import everyday_mlm as m
from .everyday_mlm import apply_decisions, candidates, dialect_swap, free_spans, skipped

KNOBS = {"t_real": 3.0, "t_unknown": 3.0, "w_ch": 1.0, "cand_min": 100, "max_d": 2, "min_len": 2, "starts": False,
         "p_ins": 0.3, "d_ins": 1.0}


@contextmanager
def patched(**kw):
    old = {k: getattr(m, k) for k in kw}
    for k, v in kw.items():
        setattr(m, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(m, k, v)


def test_candidates():
    # dictionary words 1-2 edits away, plus sound-alikes; never the word itself
    assert "doing" in candidates("dong") and "catch" in candidates("cach") and "dong" not in candidates("dong")
    assert "their" in candidates("there") and "they're" in candidates("there")  # SOUND set, apostrophe forms


def test_guards():
    # handles, links, code, quoted words, chat words, digits glued on
    text = 'ping @dave when u see https://ex.com/dong ok `dong` "dong" idk dong2 dong'
    kept = [x.group() for x in re.finditer(r"[a-z]+", text) if not skipped(text, x.start(), x.end())]
    assert kept == ["ping", "when", "see", "ok", "dong"], kept  # only the last "dong" is prose
    for w in ("rn", "bc", "ty", "np", "af"):  # two-letter chat
        assert skipped(f"ok {w} then", 3, 3 + len(w)), w


def test_free_spans():
    # words Standard changed are frozen; the MLM reads Standard's output; a gap needs both neighbours free
    src, std = "He go to scool and dong it.", "He goes to school and dong it."
    words, gaps = free_spans(src, std)
    assert [std[s:e] for s, e in words] == ["He", "to", "and", "dong", "it"], words
    assert [std[r[0]:r[1]] for _, r in gaps] == ["dong", "it"], gaps
    # A gap is one space in BOTH texts (Standard deleting a comma makes no gap; no newlines or space runs)
    assert free_spans("Well, we go.", "Well we go.")[1] == [((5, 7), (8, 10))]  # "we go" only, not "Well we"
    assert free_spans("we go\nhome", "we go\nhome")[1] == [((0, 2), (3, 5))]
    assert free_spans("we go  home", "we go  home")[1] == [((0, 2), (3, 5))]


def test_gap_guards():
    # No insert slot inside code, next to a URL or handle, inside quotes, next to chat words
    gap_words = lambda t: [t[r[0]:r[1]] for _, r in free_spans(t, t)[1]]
    assert gap_words("run `make all now` then") == []
    assert gap_words("see https://ex.com/a b ok") == ["ok"] and gap_words("ask @dave go") == []
    assert gap_words('he said "we go home" ok') == ["said"]
    assert gap_words("idk what u want") == []


def test_decisions():
    # a candidate must beat the original by t_real after the channel prior; inserts need p and delta
    prop = {"real": [{"s": 13, "e": 17, "w": "dong", "cls": "real", "orig": -9.0,
                      "cands": [["doing", -2.0, 1, -3.0, 50000], ["ding", -8.5, 1, -2.0, 900]]}],
            "ins": [{"pos": 9, "w": "want", "lp": -0.5, "delta": 2.0}, {"pos": 3, "w": "the", "lp": -3.0, "delta": 0.5}]}
    text = "We don't our dong."
    out = apply_decisions(text, prop, KNOBS)
    assert out == "We don't want our doing.", out  # -2 - 3 = -5 beats -9 by 4 >= 3; "the" fails p and delta
    assert apply_decisions(text, prop, {**KNOBS, "t_real": 5.0, "p_ins": 0.9}) == text
    assert apply_decisions(text, prop, {**KNOBS, "cand_min": 100000}) == "We don't want our dong."  # "doing" too rare for the floor
    # an insert next to a replaced word is dropped (one change per spot)
    prop2 = {"real": prop["real"], "ins": [{"pos": 13, "w": "a", "lp": -0.1, "delta": 3.0}]}
    assert apply_decisions(text, prop2, KNOBS) == "We don't our doing."
    # minor: a straight apostrophe in a candidate follows the text's curly ones
    curly = {"real": [{"s": 8, "e": 13, "w": "there", "cls": "real", "orig": -9.0, "cands": [["they're", -1.0, 2, -1.0, 50000]]}], "ins": []}
    assert apply_decisions("I can’t there going.", curly, KNOBS) == "I can’t they’re going."


def test_mp_knobs():
    # MP1: every knob off keeps CHOSEN's decision; each on leaves the word alone (never a runner-up instead)
    def one(s, w, cands, cls="unknown"):  # cands: [(candidate, gap over the original, edits)]
        return {"real": [{"s": s, "e": s + len(w), "w": w, "cls": cls, "orig": -20.0,
                          "cands": [[c, -20.0 + g, d, 0.0, 50000] for c, g, d in cands]}], "ins": []}
    t = "Do I get the dlc now"
    assert apply_decisions(t, one(13, "dlc", [("dice", 6, 2)]), KNOBS) == "Do I get the dice now"
    assert apply_decisions(t, one(13, "dlc", [("dice", 6, 2)]), {**KNOBS, "acronym": 3}) == t  # no vowel, 3 letters
    assert apply_decisions(t, one(13, "dlc", [("dice", 6, 2)], "real"), {**KNOBS, "acronym": 3}) == t  # known words too
    assert apply_decisions(t, one(13, "dlc", [("dice", 6, 2)]), {**KNOBS, "t_d2": 7}) == t  # a two-edit guess, unknown word
    assert apply_decisions(t, one(13, "dlc", [("dice", 6, 2)], "real"), {**KNOBS, "t_d2": 7}) == "Do I get the dice now"
    t2 = "my ahh got shipped back"
    ahh = [("cash", 6, 2), ("ash", 5, 1)]
    assert apply_decisions(t2, one(3, "ahh", ahh), {**KNOBS, "t_risky": 8}) == t2  # new first letter, 6 < 8; not "ash" either
    assert apply_decisions(t2, one(3, "ahh", [("cash", 9, 2)]), {**KNOBS, "t_risky": 8}) == "my cash got shipped back"
    t3 = "how many animes"
    animes = [("anime", 9, 1), ("times", 8, 2)]
    assert apply_decisions(t3, one(9, "animes", animes), KNOBS) == "how many anime"
    assert apply_decisions(t3, one(9, "animes", animes), {**KNOBS, "plural": True}) == t3
    assert apply_decisions("she said yess", one(9, "yess", [("yes", 9, 1)]), {**KNOBS, "plural": True}) == "she said yes"
    assert apply_decisions("she spoke in a friendly maner", one(24, "maner", [("manner", 6, 1)]),
                           {**KNOBS, "acronym": 3, "plural": True, "t_risky": 8, "t_d2": 7}) == "she spoke in a friendly manner"


def test_rw_knobs():
    # RWD1: the detector gates real-word candidates only, and from rw_hi lowers their margin to rw_t
    def one(w, c, gap, cls="real"):
        return {"real": [{"s": 3, "e": 3 + len(w), "w": w, "cls": cls, "orig": -20.0, "cands": [[c, -20.0 + gap, 1, 0.0, 50000]]}], "ins": []}
    t = "we form the team"
    k = {**KNOBS, "rw_gate": 0.2, "rw_hi": 0.7, "rw_t": 1.0}
    assert apply_decisions(t, one("form", "from", 6), KNOBS) == "we from the team"
    assert apply_decisions(t, m.rw_props(one("form", "from", 6), {}), k) == t  # no probability: gated
    assert apply_decisions(t, m.rw_props(one("form", "from", 6), {"3,7": 0.3}), k) == "we from the team"
    assert apply_decisions(t, m.rw_props(one("form", "from", 2), {"3,7": 0.3}), k) == t  # below t_real 3
    assert apply_decisions(t, m.rw_props(one("form", "from", 2), {"3,7": 0.8}), k) == "we from the team"  # rw_hi: margin 1
    assert apply_decisions(t, m.rw_props(one("form", "from", 6, "unknown"), {}), k) == "we from the team"  # unknown words: untouched


def test_dialects():
    # a word in only the US or only the British list is the writer's spelling
    assert dialect_swap("marvellous", "marvelous") and dialect_swap("colour", "colon") and not dialect_swap("dong", "doing")
    # Never one member of a US/GB variant pair into the other, either way
    for gb, us in (("practise", "practice"), ("licence", "license"), ("programme", "program"), ("storey", "story"), ("tyre", "tire"),
                   ("colour", "color"), ("centre", "center"), ("organise", "organize"), ("travelled", "traveled")):
        assert dialect_swap(gb, us) and dialect_swap(us, gb), (gb, us)
    assert not dialect_swap("four", "for") and not dialect_swap("then", "than") and not dialect_swap("sell", "cell")


def test_missing_words():
    """EV11: the insert prior (training-data counts, smoothed) and the gap gate; the mw knob off keeps CHOSEN's behaviour."""
    assert m.merged("I do n't want it 's".split()) == [("I", 0, 0), ("don't", 1, 2), ("want", 3, 3), ("it's", 4, 5)]
    fake = {"ins": {"get the": {"to": 30}}, "pairs": {"get the": 100}, "left": {"get": [200, {"to": 30}]},
            "right": {"the": [1000, {"to": 30}]}, "words": {"to": 30}, "n_pairs": 10000}
    real = m.prior
    m.prior = lambda: fake
    m.insert_prior.cache_clear()
    try:
        assert abs(m.insert_prior("Get", "the")["to"] - 32 / 102) < 1e-9  # own 30/100, backoff capped at 1, smoothing 2
        assert m.insert_prior("got", "the") == {}  # no counts on the left: nothing
        text = "When I get the camp."
        prop = {"real": [], "ins": [], "gaps": [{"pos": 11, "l": "get", "r": "the", "lp": {"to": -0.5, "a": -0.2}, "d": {"to": 5.0}}]}
        k = {**KNOBS, "p_ins": 1.01, "mw": True, "p_prior": 0.1, "p_mlm": 0.2, "d_mw": None}
        assert m.apply_decisions(text, prop, k) == "When I get to the camp."  # "a" is likelier to the MLM but has no prior
        assert m.apply_decisions(text, prop, {**k, "d_mw": 6.0}) == text  # the neighbours must agree when d_mw is set
        assert m.apply_decisions(text, prop, {**k, "p_prior": 0.5}) == text
        assert m.apply_decisions(text, prop, {**k, "mw": False}) == text  # off by default: CHOSEN unchanged
        assert "mw" not in m.CHOSEN
        # agree12b: the 12B must have inserted the same word between the same two words
        assert m.inserted_words(text, "When I get to the camp!") == {("get", "to", "the")}
        assert m.apply_decisions(text, prop, {**k, "agree12b": True}) == text
        assert m.apply_decisions(text, {**prop, "t12": {("get", "to", "the")}}, {**k, "agree12b": True}) == "When I get to the camp."
        # or12b: the 12B's word passes alone (no prior needed); never a copy of a neighbour
        p12 = {**prop, "t12": {("get", "into", "the")}}
        assert m.apply_decisions(text, p12, {**k, "p_prior": 0.5, "or12b": 0}) == "When I get into the camp."
        assert m.apply_decisions(text, p12, {**k, "p_prior": 0.5, "or12b": 0.1}) == text  # the MLM never saw "into" there
        dup = {"real": [], "ins": [], "gaps": [{"pos": 11, "l": "get", "r": "the", "lp": {"get": -0.1}, "d": {}}], "t12": {("get", "get", "the")}}
        assert m.apply_decisions(text, dup, {**k, "p_prior": 0.0, "or12b": 0}) == text
        # No capital "I" into all-lowercase text (as the EV8 insert path)
        low = {"real": [], "ins": [], "gaps": [{"pos": 5, "l": "when", "r": "get", "lp": {"i": -0.1}, "d": {}}], "t12": {("when", "i", "get")}}
        assert m.apply_decisions("when get the camp", low, {**k, "p_prior": 0.0, "or12b": 0}) == "when get the camp"
    finally:
        m.prior = real
        m.insert_prior.cache_clear()


def test_head():
    """EV11b: the insert head's word from t_head; off by default; never a copy of a neighbour; no capital into lowercase text."""
    text = "When I get the camp."
    hp = {"real": [], "ins": [], "head": [{"pos": 11, "l": "get", "r": "the", "none": 0.1, "top": [["to", 0.9]]}]}
    hk = {**KNOBS, "p_ins": 1.01, "head": True, "t_head": 0.8}
    assert m.apply_decisions(text, hp, hk) == "When I get to the camp."
    assert m.apply_decisions(text, hp, {**hk, "t_head": 0.95}) == text and m.apply_decisions(text, hp, {**hk, "head": False}) == text
    hp["gaps"] = [{"pos": 11, "l": "get", "r": "the", "lp": {"to": -2.0}, "d": {}}]  # MLM p(to) = 0.135
    assert m.apply_decisions(text, hp, {**hk, "head_mlm": 0.1}) == "When I get to the camp."
    assert m.apply_decisions(text, hp, {**hk, "head_mlm": 0.2}) == text  # both models must name the word
    hp["head"][0]["top"] = [["get", 0.99]]
    assert m.apply_decisions(text, hp, hk) == text
    assert "head" not in m.CHOSEN
    low = {"real": [], "ins": [], "head": [{"pos": 5, "l": "when", "r": "get", "none": 0.0, "top": [["i", 0.99]]}]}
    assert m.apply_decisions("when get the camp", low, hk) == "when get the camp"  # no capital here either
    # The head reads one sentence at a time (as trained, 128 tokens); a gap across two sentences is no slot
    parts = [(0, "We go home."), (12, "They was there")]
    gaps = [((0, 2), (3, 5)), ((6, 10), (12, 16)), ((12, 16), (17, 20))]
    assert m.by_sentence(gaps, parts) == [(0, "We go home.", [gaps[0]]), (12, "They was there", [gaps[2]])]


def test_cache_keyed_by_source_and_std():
    """The passes depend on the source (free_spans), so an item and its twin never share a cache entry, and a cache
    made for another Standard or backend is refused."""
    item, twin = ("He go home now.", "He goes home now."), ("He goes home now.", "He goes home now.")
    seen = []

    def fake_propose(text, words, gaps, has_caps=True, real_words=True):
        seen.append(len(words))
        return {"real": [], "ins": [], "n": len(words)}
    with tempfile.TemporaryDirectory() as tmp, patched(pairs=lambda name: [item, twin], propose=fake_propose,
                                                       cache=lambda name: Path(tmp) / f"{name}.json", OLD=Path(tmp) / "none"):
        m.props_of.cache_clear()
        m.propose_set("x")
        props = m.props_of("x")
        assert props[m.key(*item)]["n"] == 3 and props[m.key(*twin)]["n"] == 4, props  # the twin's "goes" is free
        got = json.loads((Path(tmp) / "x.json").read_text(encoding="utf-8"))
        assert set(got["header"]) >= {"version", "backend", "standard"}, got["header"]
        got["header"]["standard"] = {"pairs_sha256": "another Standard"}
        (Path(tmp) / "x.json").write_text(json.dumps(got), encoding="utf-8")
        m.props_of.cache_clear()
        try:
            m.props_of("x")
            raise AssertionError("a stale cache was read")
        except SystemExit:
            pass
        m.props_of.cache_clear()


def main():
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for f in tests:
        f()
    print(f"test_everyday_mlm ok ({len(tests)} tests)")


if __name__ == "__main__":
    main()
