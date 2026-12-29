"""gate() drops the edits the 12B was unsure of and keeps the rest."""
from nitpicky_eval.clean_12b import gate


def pieces(words, sure):
    return [[" " + w, sure.get(w, -0.01)] for w in words.split()] + [["<eos>", -0.01]]


def test_gate_drops_only_the_unsure_edit():
    text, out = "He go home because he were tired .", "He went home since he was tired ."
    lp = pieces(out, {"since": -1.5, "went": -0.1, "was": -0.2})
    assert gate(text, out, lp, -1.0) == "He went home because he was tired ."
    assert gate(text, out, lp, -2.0) == out
    assert gate(text, out, lp, -0.15) == "He went home because he were tired ."


def test_gate_deletion_reads_the_next_piece():
    text, out = "It is is fine .", "It is fine ."
    assert gate(text, out, pieces(out, {}), -1.0) == out
    assert gate(text, out, pieces(out, {"fine": -3.0}), -1.0) == text


def test_gate_leaves_unscored_answers():
    assert gate("All fine.", "All fine.", None, -1.0) == "All fine."
