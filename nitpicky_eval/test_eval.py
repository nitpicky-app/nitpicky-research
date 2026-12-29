"""Checks on hand-scored examples. Run: uv run python -m nitpicky_eval.test_eval"""
import tempfile

import numpy as np
from pathlib import Path

from .__main__ import main
from .baselines import detok
from .detector import mean_shift
from .rewrite import score as score_rewrites
from .significance import compare, compare_shares
from .voice import added_tells

GOLD = """S I likes cats .
A 1 2|||R:VERB:SVA|||like|||REQUIRED|||-NONE-|||0

S The dog → runs .

S She go home .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0
"""

# Two annotators who disagree; the scorer should pick whichever suits the output best.
TWO_CODERS = """S He go .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0
A 1 2|||R:VERB:TENSE|||went|||REQUIRED|||-NONE-|||1
"""


def run(tmp, ref, hyp_lines, *flags):
    ref_path, hyp_path = Path(tmp, "ref.m2"), Path(tmp, "hyp.txt")
    ref_path.write_text(ref, encoding="utf-8", newline="\n")
    hyp_path.write_text("\n".join(hyp_lines) + "\n", encoding="utf-8")
    return main(["--ref", str(ref_path), "--hyp", str(hyp_path), "--out", str(Path(tmp, "r.json")), *flags])


def test_all():
    with tempfile.TemporaryDirectory() as tmp:
        # One right, one false edit on a clean sentence containing non-cp1252 text, one missed.
        r = run(tmp, GOLD, ["I like cats .", "The big dog → runs .", "She go home ."], "--tokenized")
        c = r["correction"]
        assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 1), c
        assert (c["precision"], c["recall"], c["f0.5"]) == (0.5, 0.5, 0.5), c
        v = r["voice"]
        assert abs(v["sentences_changed"] - 2 / 3) < 1e-9, v
        assert abs(v["words_changed"] - 2 / 13) < 1e-9, v
        assert v["clean_sentences"] == 1 and v["clean_sentences_touched"] == 1, v

        # Copying the source changes nothing and finds nothing.
        r = run(tmp, GOLD, ["I likes cats .", "The dog → runs .", "She go home ."])
        assert (r["correction"]["tp"], r["correction"]["fp"], r["correction"]["fn"]) == (0, 0, 2), r
        assert r["voice"]["words_changed"] == 0 and r["voice"]["clean_sentences_touched"] == 0, r

        # Raw model output is tokenized before scoring, so a detached full stop is not an edit.
        r = run(tmp, GOLD, ["I like cats.", "The dog → runs.", "She goes home."])
        assert (r["correction"]["tp"], r["correction"]["fp"], r["correction"]["fn"]) == (2, 0, 0), r
        assert r["voice"]["clean_sentences_touched"] == 0, r

        # Returning its raw input unchanged is no edit, even if the gold tokens split it differently.
        hyps = ["I likes well-known cats.", "The dog → runs.", "She go home."]
        Path(tmp, "in.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        split = GOLD.replace("I likes cats .", "I likes well - known cats .")
        r = run(tmp, split, hyps, "--input", str(Path(tmp, "in.txt")))
        assert (r["correction"]["tp"], r["correction"]["fp"]) == (0, 0), r
        assert r["detection"]["fp"] == 0, r
        assert r["voice"]["words_changed"] == 0 and r["voice"]["sentences_changed"] == 0, r

        # Only the real change counts when one sentence is edited.
        r = run(tmp, split, ["I like well-known cats.", *hyps[1:]], "--input", str(Path(tmp, "in.txt")))
        assert (r["correction"]["tp"], r["correction"]["fp"]) == (1, 0), r
        assert r["voice"]["sentences_changed"] == 1 / 3, r

        # Empty output is a run of deletions, not a crash.
        r = run(tmp, GOLD, ["", "The dog → runs .", "She go home ."], "--tokenized")
        assert r["correction"]["fp"] >= 1 and r["voice"]["sentences_changed"] > 0, r

        # Either annotator's correction counts.
        for hyp in ("He goes .", "He went ."):
            r = run(tmp, TWO_CODERS, [hyp], "--tokenized")
            assert (r["correction"]["tp"], r["correction"]["fp"], r["correction"]["fn"]) == (1, 0, 0), r

        # AI tells are counted in the report.
        r = run(tmp, GOLD, ["I likes cats .", "The dog → seamlessly runs .", "She go home ."], "--tokenized")
        assert r["voice"]["ai_tells_added"] == {"seamlessly": 1}, r
        assert abs(r["voice"]["sentences_adding_ai_tells"] - 1 / 3) < 1e-9, r

        # A truncated output file is refused, not silently scored.
        try:
            run(tmp, GOLD, ["only one line"])
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError("line count mismatch was not refused")

    assert detok('He said " hi there " , do n\'t go .') == 'He said "hi there", don\'t go.'
    assert detok('An odd " quote .') == 'An odd " quote.'
    assert detok("( yes ) it 's 5 % .") == "(yes) it's 5%."

    assert added_tells("We use it.", "We leverage it.") == ["leverage"]
    assert added_tells("We leverage it.", "We leverage it.") == []
    assert added_tells("We use it.", "Furthermore, we use it.") == ["furthermore"]
    assert added_tells("We use it.", "Its robustness helps.") == []
    assert added_tells("A leverage.", "A leverage, leverage.") == ["leverage"]

    shift = mean_shift(lambda texts: [0.5 if t == "edited" else 0.25 for t in texts], ["a", "b"], ["edited", "b"])
    assert abs(shift["mean_change"] - 0.125) < 1e-9, shift

    src = "Sam Lee paid 300 dollars in Paris, and he did not regret it at all."
    rewrites = {
        "Sam Lee handed over 300 dollars when he was in Paris and never once felt bad about it.": "usable",
        src: "nearly_unchanged",
        "Sam Lee paid 400 dollars in Paris, and he did not regret it at all, not one bit, not ever.": "numbers",
        "A man paid 300 dollars somewhere in Paris, and he did not regret spending it at all.": "names",
        "Sam Lee paid 300 dollars in Paris, a move that was pivotal, and he did not regret it.": "tell",
        "Sam Lee paid 300 dollars in Paris, ensuring that nobody could say he had any regrets.": "pattern",
    }
    for out, expected in rewrites.items():
        result = score_rewrites([{"source": "t", "text": src}], [out], set("a an and he".split()))
        assert (result["usable"] == 1) == (expected == "usable"), (out, result)
        check = {"nearly_unchanged": result["nearly_unchanged"], "numbers": result["problems"].get("numbers_lost"),
                 "names": result["problems"].get("names_missing"), "tell": result["adds_ai_tells"], "pattern": result["adds_ai_patterns"]}
        assert expected == "usable" or check[expected] == 1, (out, result)
    misspelled = score_rewrites([{"source": "t", "text": "We went home."}], ["We wentt home."], {"we", "home"})
    assert misspelled["unknown_words_added"] == {"wentt": 1}, misspelled


def test_confidence():
    from .confidence import edit_margins, outputs_at
    tok = lambda text, lp, *alts: {"bytes": list(text.encode()), "token": text, "logprob": lp,
                                   "top_logprobs": [{"bytes": list(text.encode()), "token": text, "logprob": lp}] + [{"bytes": list(a.encode()), "token": a, "logprob": l} for a, l in alts]}
    src = "She go to school every days."
    reply = {"content": " She goes to school every day.", "completion_probabilities": [
        tok(" She", -0.01), tok(" goes", -0.03, (" go", -2.0)), tok(" to", 0.0), tok(" school", 0.0), tok(" every", 0.0),
        tok(" day", -0.5, (" days", -0.9)), tok(".", 0.0)]}
    scored = edit_margins(src, reply)
    assert [(src[e["start"]:e["end"]], e["replacement"]) for e, _ in scored] == [("go", "goes"), ("days", "day")], scored
    assert abs(scored[0][1] - 1.97) < 1e-6 and abs(scored[1][1] - 0.4) < 1e-6, scored
    # A threshold between the two keeps only the sure edit; the sentence gate keeps both or neither.
    assert outputs_at([src], [scored], 1.0, gate=False) == ["She goes to school every days."]
    assert outputs_at([src], [scored], 1.0, gate=True) == ["She goes to school every day."]
    assert outputs_at([src], [scored], 3.0, gate=True) == [src] and outputs_at([src], [scored], 0, gate=False) == ["She goes to school every day."]
    # A copy token missing from the alternatives makes the edit at least as sure as the least likely alternative.
    reply2 = {"content": " She goes.", "completion_probabilities": [tok(" She", 0.0), tok(" goes", -0.1, (" ran", -6.0)), tok(".", 0.0)]}
    assert abs(edit_margins("She go.", reply2)[0][1] - 5.9) < 1e-6


if __name__ == "__main__":
    test_all()
    test_confidence()
    # A model compared with itself has no gap; one that's right more often has a clear one.
    worse = np.array([[0, 1, 1], [1, 0, 0]] * 200)
    better = np.array([[1, 0, 0], [1, 0, 0]] * 200)
    assert compare(worse, worse, rounds=100)[2:] == (0, 0)
    assert compare(better, worse, rounds=200)[2] > 0
    calm, busy = np.array([False, False, False, True] * 100), np.array([True, True, False, True] * 100)
    assert compare_shares(calm, busy, rounds=200)[:2] == (0.25, 0.75) and compare_shares(calm, busy, rounds=200)[3] < 0

    print("\nALL CHECKS PASSED")
