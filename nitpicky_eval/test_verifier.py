"""The app's own edits stay, and an extra edit from the bold run joins only when the checker accepts it."""
from nitpicky_eval.verifier import extras, merged

TEXT = "He go home and eat cake ."
USUAL, BOLD = "He goes home and eat cake .", "He went home and eats the cake ."


def test_extras_leave_the_usual_edits_alone():
    got = extras(TEXT, USUAL, BOLD)
    assert [(TEXT[e["start"]:e["end"]], e["replacement"]) for e in got] == [("eat", "eats the")]  # "went" touches the app's own "goes"


def test_extras_never_move_a_tense():
    text = "The number of people who go abroad increase ."
    got = extras(text, text, "The number of people who went abroad increases .")
    assert [(text[e["start"]:e["end"]], e["replacement"]) for e in got] == [("increase", "increases")]


def test_merged_adds_only_accepted_edits():
    extra = extras(TEXT, USUAL, BOLD)
    assert merged(TEXT, USUAL, extra, [0.9], 0.8) == "He goes home and eats the cake ."
    assert merged(TEXT, USUAL, extra, [0.7], 0.8) == USUAL
    assert merged(TEXT, TEXT, [], [], 0.8) == TEXT
