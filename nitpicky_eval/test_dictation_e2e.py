"""Checks for the dictation end-to-end measure's grammar step. Run: uv run --no-sync python -m nitpicky_eval.test_dictation_e2e"""
from .dictation_e2e import grammar_effect


def row(kind, said, heard, cleaned, grammared, expected):
    return {"kind": kind, "said": said, "heard": heard, "cleaned": cleaned, "grammared": grammared, "expected": expected, "expectedCorrected": expected}


def test_grammar_effect_counts_what_the_step_changed_helped_and_hurt():
    rows = [
        row("filler", "um I wanted it", "Um, I wanted it.", "I wanted it.", "I wanted it.", "I wanted it."),            # grammar step changed nothing
        row("filler", "um he go home", "Um, he go home.", "He go home.", "He goes home.", "He goes home."),              # helped: the clean-up was not exact, the grammar step made it so
        row("unchanged", "She went home.", "She went home.", "She went home.", "She went home!", "She went home."),        # hurt: was exact, no longer; a false change on a must-not-change clip
        row("unchanged", "It is fine.", "It is fine.", "It is fine.", "It is fine.", "It is fine."),                      # left alone
        row("filler", "so uh we left", "So, uh, we left.", "So we left.", "So we leave.", "So we left."),                 # hurt too, the other way
    ]
    got = grammar_effect(rows)
    assert got["changed"] == 3, got                          # clips the grammar step changed
    assert got["helped"] == 1 and got["hurt"] == 2, got      # became equal to the reference / stopped being equal to it
    assert got["falseChanges"] == [1, 2], got                 # of the must-not-change clips, how many the whole chain changed from what the speech model heard
    assert got["falseChangesByCleanup"] == [0, 2], got        # and how many clean-up B alone changed
    assert got["exactCorrected"] == [3, 5] and got["exactCorrectedBefore"] == [4, 5], got
    assert got["recall"][1] == 3 and got["clips"] == 5, got


def test_grammar_effect_of_nothing_is_zero():
    got = grammar_effect([row("unchanged", "a b.", "a b.", "a b.", "a b.", "a b.")])
    assert (got["changed"], got["helped"], got["hurt"], got["falseChanges"]) == (0, 0, 0, [0, 1])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
