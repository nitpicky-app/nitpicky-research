"""provenance.Trace, which rule made each change. The same two cases are in extension/tests/engine/test-text-stage.js
(llm-engine.js Trace) and desktop/engine/src/provenance.rs; the examples' rule ids (test_rules ids) hold the three to each other.

uv run --no-sync python -m nitpicky_model.test_provenance
"""
from nitpicky_model.provenance import DEFAULT, Trace, diff_groups, rule_of


def test_a_trace_keeps_the_first_rule_of_a_region():
    t = Trace("teh cat sat on mat")
    t.step("the cat sat on mat", "spelling")
    t.step("The cat sat on mat", "capitals")  # touches the spelling mark: it keeps its rule
    t.step("The cat sat on the mat", "missing-words")
    assert t.owners() == [(0, 3, "spelling"), (15, 15, "missing-words")], t.owners()
    assert t.rules() == ["missing-words", "spelling"]


def test_a_table_fix_that_takes_in_a_spelling_fix_is_the_tables():
    t = Trace("Please reevrt back to me")
    t.step("Please revert back to me", "spelling")
    t.step("Please revert to me", "phrases")
    assert t.owners() == [(7, 18, "phrases")], t.owners()


def test_edits_made_together_and_a_change_nobody_claims():
    t = Trace("I dont know hes here  now")
    t.edits([{"start": 2, "end": 6, "replacement": "don't", "rule": "contractions"}, {"start": 12, "end": 15, "replacement": "he's", "rule": "contractions"}])
    t.step("I don't know he's here now")  # the doubled space goes: nobody's rule
    owners = t.owners()
    assert [r for _, _, r in owners] == ["contractions", "contractions", DEFAULT], owners
    assert [(a, b) for a, b, _ in owners] == [(2, 6), (12, 15), (20, 22)], owners
    assert rule_of(owners, 0, 6) == "contractions" and rule_of(owners, 19, 23) == DEFAULT and rule_of([], 0, 9) == DEFAULT


def test_a_change_that_is_undone_is_no_owner():
    t = Trace("It was fine")
    t.step("It was fine.", "grammar-model")
    t.step("It was fine", "final-stop")
    assert t.owners() == [] and t.rules() == []


def test_groups_are_not_widened():
    assert diff_groups("a b", "a b c") == [(3, 3, 3, 5)]
    assert diff_groups("same", "same") == []


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
